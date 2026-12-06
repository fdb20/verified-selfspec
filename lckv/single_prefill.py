"""Prefill attention with one single-request FlashInfer call per row, for long contexts.

FlashInfer 0.1.6's batch prefill splits a long KV into partitions and merges them; once
it merges 8 or more, the result is not reproducible run to run, and on the H100 the 256K
prefill hit a merge race from layer 5 on. ``single_prefill_with_kv_cache`` over each
row's KV gave byte-identical prefills at 32K and 256K, so every long-context run uses it.

``install_single_prefill`` replaces the prefill wrapper's ``plan`` (to record each row's
query range and pages) and ``run``. MagicDec keeps a row's pages contiguous, so each row's
keys and values are copied into one reusable pair of scratch buffers and passed as plain
views; allocating a new tensor per chunk size fragmented the allocator by 34 GB at 256K.
The scratch is freed when ``encode`` returns; prefill calls made outside ``encode`` (fused
admission's prompt chunks) keep it for the rest of the run.
"""

from __future__ import annotations

from functools import partial

import torch

NAMES = ("qo_indptr", "paged_kv_indptr", "paged_kv_indices", "paged_kv_last_page_len")


class SinglePrefill:
    def __init__(self, engine):
        config = engine.model.config
        self.engine, self.page_size = engine, engine.page_size
        self.kv_heads, self.head_dim = config.n_local_heads, config.dim // config.n_head
        self.rows = None
        self.keys = self.values = None

    def plan(self, native, *args, **kwargs):
        values = dict(zip(NAMES, args)) | {n: kwargs[n] for n in NAMES if n in kwargs}
        qo = values["qo_indptr"].tolist()
        indptr = values["paged_kv_indptr"].tolist()
        indices = values["paged_kv_indices"].tolist()
        last = values["paged_kv_last_page_len"].tolist()
        self.rows = []
        for row in range(len(last)):
            pages = indices[indptr[row] : indptr[row + 1]]
            length = (len(pages) - 1) * self.page_size + last[row]
            self.rows.append((qo[row], qo[row + 1], pages[0], pages[0] + len(pages), length))
        return native(*args, **kwargs)

    def _scratch(self, kv_cache, pages):
        if self.keys is None or self.keys.shape[0] < pages:
            pages = max(pages, self.engine.max_num_pages_per_request)
            shape = (pages, self.page_size, self.kv_heads, self.head_dim)
            self.keys = torch.empty(shape, dtype=kv_cache.dtype, device=kv_cache.device)
            self.values = torch.empty(shape, dtype=kv_cache.dtype, device=kv_cache.device)
        return self.keys, self.values

    def run(self, q, kv_cache):
        import flashinfer

        outputs = []
        for start, stop, first, end, length in self.rows:
            pages = end - first
            keys, values = self._scratch(kv_cache, pages)
            keys[:pages].copy_(kv_cache[first:end, 0])
            values[:pages].copy_(kv_cache[first:end, 1])
            flat = pages * self.page_size
            outputs.append(
                flashinfer.single_prefill_with_kv_cache(
                    q[start:stop],
                    keys[:pages].view(flat, self.kv_heads, self.head_dim)[:length],
                    values[:pages].view(flat, self.kv_heads, self.head_dim)[:length],
                    causal=True,
                    kv_layout="NHD",
                )
            )
        return outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=0)

    def release(self):
        self.keys = self.values = None


def install_single_prefill(engine):
    mode = SinglePrefill(engine)
    wrapper = engine.prefill_wrapper
    wrapper.plan = partial(mode.plan, wrapper.plan)
    wrapper.run = mode.run
    encode = engine.encode

    def encode_and_release(*args, **kwargs):
        try:
            return encode(*args, **kwargs)
        finally:
            mode.release()

    engine.encode = encode_and_release
    return mode
