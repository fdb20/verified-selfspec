"""Prefill layer by layer, so the full target cache never sits on the GPU.

MagicDec's ``encode`` runs every 128-token chunk through all layers, so all layers'
target caches stay on the GPU until the last chunk. ``streamed_encode`` runs the same
per-chunk calls in layer-major order instead: every chunk through layer 0, then every
chunk through layer 1, and so on. Each layer's cache fills one staging slot, SnapKV
runs as usual in the layer's last chunk, and the slot is copied to the host store before
the next layer reuses it. The hidden states of all chunks are kept between layers.

``build_streamed_engine`` sets up MagicDec's caches without the full target buffers.
"""

from __future__ import annotations

import sys
from contextlib import contextmanager
from types import SimpleNamespace

import torch

CHUNK = 128


@contextmanager
def _targetless_kv_cache(module, *, direct_draft):
    native = module.KVCache

    class TargetlessKVCache(native):
        """MagicDec's KVCache without the target allocation."""

        def __init__(
            self,
            max_num_pages,
            page_size,
            n_heads,
            head_dim,
            dtype=torch.bfloat16,
            spec=False,
            draft_max_num_pages=0,
        ):
            torch.nn.Module.__init__(self)
            self.register_buffer("kv_cache", None)
            if spec:
                shape = (draft_max_num_pages, 2, page_size, n_heads, head_dim)
                draft = None if direct_draft else torch.zeros(shape, dtype=dtype)
                self.register_buffer("draft_cache", draft)
            self.target_shape = (max_num_pages, 2, page_size, n_heads, head_dim)
            self.target_dtype = dtype

    module.KVCache = TargetlessKVCache
    try:
        yield
    finally:
        module.KVCache = native


def build_streamed_engine(engine, setup, *, draft_allocation="late"):
    """Run ``setup`` (MagicDec's ``setup_caches``) without allocating target caches.

    ``draft_allocation="direct"`` also skips MagicDec's own draft cache: SnapKV then
    writes into the regrown one (``lckv.paged_cache``).
    """
    module = sys.modules[type(engine.model).__module__]
    with _targetless_kv_cache(module, direct_draft=draft_allocation == "direct"):
        setup()
    cache = engine.model.layers[0].attention.kv_cache
    engine.streamed_geometry = SimpleNamespace(
        shape=cache.target_shape,
        dtype=cache.target_dtype,
        device=torch.device(engine.device),
        draft_allocation=draft_allocation,
    )
    return engine.streamed_geometry


def chunk_plan(engine, length, *, draft_stride=None):
    """The per-chunk arguments of MagicDec's ``encode`` (``clear_kv`` then ``pre_encode``
    for each chunk), without planning or touching any cache. Leaves the engine's page
    tables where ``encode`` leaves them."""
    device, batch = engine.device, engine.batch_size

    def int32(values):
        return values.to(dtype=torch.int32, device=device)

    engine.cachelens.zero_()
    engine.qo_indptr = int32(torch.arange(batch + 1))
    engine.paged_kv_indptr = int32(torch.arange(batch + 1))
    engine.paged_kv_indices = torch.empty(engine.max_num_pages, dtype=torch.int32, device=device)
    engine.paged_kv_last_page_len = int32(torch.zeros(batch))
    engine.num_pages_per_request = int32(torch.zeros(batch))
    engine.draft_cachelens.zero_()
    draft_pages = engine.draft_budget // engine.page_size + 1
    engine.draft_paged_kv_indptr = int32(torch.arange(batch + 1) * draft_pages)
    engine.draft_paged_kv_last_page_len = int32(torch.ones(batch))
    if draft_stride is None:
        engine.draft_paged_kv_indices = int32(torch.arange(engine.draft_num_pages))
    else:  # SnapKV writes straight into the regrown draft cache
        engine.draft_paged_kv_indices = int32(
            torch.tensor([r * draft_stride + p for r in range(batch) for p in range(draft_pages)])
        )
    chunks = []
    for start in range(0, length, CHUNK):
        width = min(CHUNK, length - start)
        engine.num_pages_per_request += 1
        stride = engine.max_num_pages_per_request
        engine.paged_kv_indices = torch.cat(
            [
                int32(torch.arange(r * stride, r * stride + int(n)))
                for r, n in enumerate(engine.num_pages_per_request.tolist())
            ]
        )
        engine.paged_kv_indptr[1:] = torch.cumsum(engine.num_pages_per_request, dim=0)
        engine.paged_kv_last_page_len = int32(torch.full((batch,), width))
        chunks.append(
            SimpleNamespace(
                start=start,
                end=start + width,
                is_last=width != CHUNK,  # as in encode: SnapKV runs in the short last chunk
                input_pos=engine.cachelens.clone(),
                qo_indptr=engine.qo_indptr * width,
                paged_kv_indices=engine.paged_kv_indices,
                paged_kv_indptr=engine.paged_kv_indptr.clone(),
                paged_kv_last_page_len=engine.paged_kv_last_page_len,
            )
        )
        engine.cachelens += width
    engine.draft_cachelens.copy_(engine.cachelens)
    return chunks


def streamed_encode(engine, input_ids, controller, *, draft_stride=None):
    """Layer-major replacement for ``engine.encode``; returns the last chunk's argmax."""
    model, config = engine.model, engine.model.config
    caches = [layer.attention.kv_cache for layer in model.layers]
    length = input_ids.shape[1]
    with torch.inference_mode():
        for cache in caches:
            cache.draft_cache.zero_()
        chunks = chunk_plan(engine, length, draft_stride=draft_stride)
        hidden = [model.tok_embeddings(input_ids[:, c.start : c.end]) for c in chunks]
        snapkv = (
            engine.draft_paged_kv_indptr,
            engine.draft_paged_kv_indices,
            engine.draft_paged_kv_last_page_len,
        )

        def compute_layer(index, slot):
            layer, cache = model.layers[index], caches[index]
            cache.kv_cache = slot
            try:
                for i, chunk in enumerate(chunks):
                    engine.prefill_wrapper.plan(
                        qo_indptr=chunk.qo_indptr,
                        paged_kv_indptr=chunk.paged_kv_indptr,
                        paged_kv_indices=chunk.paged_kv_indices,
                        paged_kv_last_page_len=chunk.paged_kv_last_page_len,
                        num_qo_heads=config.n_head,
                        num_kv_heads=config.n_local_heads,
                        head_dim=config.head_dim,
                        page_size=engine.page_size,
                        q_data_type=engine.dtype,
                        causal=True,
                    )
                    hidden[i] = layer.prefill(
                        hidden[i],
                        chunk.input_pos,
                        chunk.qo_indptr,
                        chunk.paged_kv_indices,
                        chunk.paged_kv_indptr,
                        chunk.paged_kv_last_page_len,
                        *((True, *snapkv) if chunk.is_last else (None, None, None, None)),
                    )
            finally:
                cache.kv_cache = None

        controller.initialize_streamed([length] * engine.batch_size, compute_layer)
        # MagicDec's encode keeps only the last chunk's predictions.
        return torch.argmax(model.output(model.norm(hidden[-1])), dim=-1)
