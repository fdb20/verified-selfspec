"""Run MagicDec's SnapKV engine on CPU with reference implementations of FlashInfer.

The model and backend are MagicDec's own files (``tests/magicdec``). FlashInfer's paged
attention, KV append and RoPE, and ``einops.rearrange``, are replaced by small reference
implementations, so the tests check scheduling, page tables and cache contents, not GPU
kernel arithmetic. The model is a 3-layer, 128-wide Qwen-shaped transformer.

The stand-ins keep FlashInfer 0.1.6's contract where a mistake would only show on a GPU:
in CUDA-graph mode ``plan`` copies the layout into the buffers given at construction
(MagicDec gives the engine's own tensors) and ``run`` reads those buffers, so a layout
changed between plan and run, a batch-size change or an index buffer overflow raises.
The engine is built in inference mode, as MagicDec's is, so in-place writes to its tensors
outside inference mode raise too.
"""

from __future__ import annotations

import importlib.util
import math
import sys
import types
from pathlib import Path

import torch

SOURCE = Path(__file__).resolve().parent / "magicdec"
_LOADED = {}


class PagedWrapper:
    """``BatchPrefillWithPagedKVCacheWrapper``: ``plan`` records the layout, ``run`` attends."""

    def __init__(
        self,
        workspace,
        layout,
        use_cuda_graph=False,
        qo_indptr_buf=None,
        paged_kv_indptr_buf=None,
        paged_kv_indices_buf=None,
        paged_kv_last_page_len_buf=None,
    ):
        self.graph = use_cuda_graph
        self.buffers = (
            qo_indptr_buf,
            paged_kv_indptr_buf,
            paged_kv_indices_buf,
            paged_kv_last_page_len_buf,
        )
        self._plan = None

    def plan(
        self,
        qo_indptr,
        paged_kv_indptr,
        paged_kv_indices,
        paged_kv_last_page_len,
        num_qo_heads,
        num_kv_heads,
        head_dim,
        page_size,
        q_data_type=None,
        causal=True,
    ):
        layout = (qo_indptr, paged_kv_indptr, paged_kv_indices, paged_kv_last_page_len)
        assert all(t.dtype == torch.int32 and t.is_contiguous() for t in layout)
        if self.graph:
            qo, ptr, idx, last = self.buffers
            if len(qo_indptr) != len(qo):
                raise ValueError("CUDA-graph mode fixes the batch size")
            if len(paged_kv_indices) > len(idx):
                raise ValueError("page indices exceed the wrapper's buffer")
            qo.copy_(qo_indptr)
            ptr.copy_(paged_kv_indptr)
            idx[: len(paged_kv_indices)].copy_(paged_kv_indices)
            last.copy_(paged_kv_last_page_len)
            layout = (qo, ptr, idx, last)
        # FlashInfer schedules the kernels from host copies of these two arrays.
        self.scheduled = (layout[0].tolist(), layout[1].tolist())
        self._plan = (*layout, num_qo_heads, num_kv_heads, head_dim, page_size, causal)

    def run(self, q, kv_cache):
        qo, ptr, idx, last, heads, kv_heads, dim, page, causal = self._plan
        if (qo.tolist(), ptr.tolist()) != self.scheduled:
            raise RuntimeError("the planned layout changed before run")
        assert q.is_contiguous() and int(qo[-1]) == q.shape[0]
        output = torch.empty_like(q)
        for row in range(last.numel()):
            q0, q1 = int(qo[row]), int(qo[row + 1])
            pages = idx[int(ptr[row]) : int(ptr[row + 1])].long()
            assert 0 <= int(pages.min()) and int(pages.max()) < kv_cache.shape[0]
            length = (pages.numel() - 1) * page + int(last[row])
            keys = kv_cache[pages, 0].reshape(-1, kv_heads, dim)[:length]
            values = kv_cache[pages, 1].reshape(-1, kv_heads, dim)[:length]
            output[q0:q1] = attend(q[q0:q1], keys, values, causal)
        return output


def attend(q, k, v, causal):
    count, heads, dim = q.shape
    length, repeat = k.shape[0], heads // k.shape[1]
    keys = k.float().repeat_interleave(repeat, dim=1)
    values = v.float().repeat_interleave(repeat, dim=1)
    scores = torch.einsum("nhd,lhd->hnl", q.float(), keys) / math.sqrt(dim)
    if causal:
        visible = torch.arange(length).unsqueeze(0) <= (
            length - count + torch.arange(count).unsqueeze(1)
        )
        scores = scores.masked_fill(~visible.unsqueeze(0), float("-inf"))
    return torch.einsum("hnl,lhd->nhd", torch.softmax(scores, dim=-1), values).to(q.dtype)


def single_prefill_with_kv_cache(q, k, v, causal=True, kv_layout="NHD"):
    assert q.dim() == k.dim() == 3 and k.shape == v.shape and k.shape[0] >= q.shape[0]
    return attend(q, k, v, causal)


def append_paged_kv_cache(k, v, append_indptr, kv_cache, indices, indptr, last_len):
    assert all(t.is_contiguous() for t in (k, v, kv_cache, indices))
    page = kv_cache.shape[2]
    for row in range(last_len.numel()):
        a0, a1 = int(append_indptr[row]), int(append_indptr[row + 1])
        if a1 == a0:
            continue
        pages = indices[int(indptr[row]) : int(indptr[row + 1])].long()
        total = (pages.numel() - 1) * page + int(last_len[row])
        assert total >= a1 - a0 and int(pages.max()) < kv_cache.shape[0]
        positions = torch.arange(total - (a1 - a0), total)
        kv_cache[pages[positions // page], 0, positions % page] = k[a0:a1].to(kv_cache.dtype)
        kv_cache[pages[positions // page], 1, positions % page] = v[a0:a1].to(kv_cache.dtype)


def apply_rope(q, k, indptr, offsets, interleave=True, rope_scale=1.0, rope_theta=1e4):
    positions = torch.empty(q.shape[0], dtype=torch.float32)
    for row in range(offsets.numel()):
        start, end = int(indptr[row]), int(indptr[row + 1])
        positions[start:end] = torch.arange(end - start, dtype=torch.float32) + float(offsets[row])
    dim = q.shape[-1]
    frequency = rope_theta ** (-torch.arange(0, dim, 2, dtype=torch.float32) / dim)
    angle = (positions / rope_scale).unsqueeze(1) * frequency.unsqueeze(0)
    cos, sin = angle.cos().unsqueeze(1), angle.sin().unsqueeze(1)

    def rotate(x):
        value = x.float()
        even, odd = value[..., 0::2], value[..., 1::2]
        result = torch.empty_like(value)
        result[..., 0::2] = even * cos - odd * sin
        result[..., 1::2] = even * sin + odd * cos
        return result.to(x.dtype)

    return rotate(q), rotate(k)


def rearrange(tensor, pattern, **sizes):
    """The three patterns MagicDec's SnapKV selection uses."""
    if pattern == "b (h r) l d -> b h (r l) d":
        b, hr, length, d = tensor.shape
        return tensor.reshape(b, hr // sizes["r"], sizes["r"] * length, d)
    if pattern == "b h (r l) s -> b (h r) l s":
        b, h, rl, s = tensor.shape
        return tensor.reshape(b, h * sizes["r"], rl // sizes["r"], s)
    if pattern == "b (h r) s -> b h r s":
        b, hr, s = tensor.shape
        return tensor.reshape(b, sizes["h"], hr // sizes["h"], s)
    raise ValueError(pattern)


def fake_flashinfer():
    module = types.ModuleType("flashinfer")
    module.__version__ = "0.1.6+cpu"
    module.BatchPrefillWithPagedKVCacheWrapper = PagedWrapper
    module.single_prefill_with_kv_cache = single_prefill_with_kv_cache
    module.append_paged_kv_cache = append_paged_kv_cache
    module.rope = types.SimpleNamespace(apply_rope=apply_rope, apply_llama31_rope=None)
    return module


def load():
    """Import MagicDec's model and backend once, against the stand-ins."""
    if _LOADED:
        return _LOADED["model"], _LOADED["backend"]
    try:
        torch.ops.mylib.update_kv  # noqa: B018
    except (AttributeError, RuntimeError):
        torch.library.define(
            "mylib::update_kv",
            "(Tensor k, Tensor v, Tensor kv_append_indptr, Tensor(a!) kv_cache, "
            "Tensor kv_page_indices, Tensor kv_page_indptr, Tensor cachelen) -> ()",
        )
        torch.library.impl("mylib::update_kv", "cpu")(append_paged_kv_cache)
    names = (
        "flashinfer",
        "einops",
        "MagicDec",
        "MagicDec.Engine",
        "MagicDec.Engine.SnapKV",
        "MagicDec.Engine.SnapKV.model",
        "MagicDec.Engine.utils",
    )
    saved = {name: sys.modules.get(name) for name in names}
    try:
        sys.modules["flashinfer"] = fake_flashinfer()
        sys.modules["einops"] = types.SimpleNamespace(rearrange=rearrange)
        model = _import("magicdec_cpu_model", SOURCE / "model.py")
        for name in ("MagicDec", "MagicDec.Engine", "MagicDec.Engine.SnapKV"):
            sys.modules[name] = types.ModuleType(name)
        sys.modules["MagicDec.Engine.SnapKV.model"] = model
        sys.modules["MagicDec.Engine.utils"] = types.SimpleNamespace(load_model_snapKV=None)
        backend = _import("magicdec_cpu_backend", SOURCE / "backend.py")
    finally:
        for name, value in saved.items():
            if value is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = value
    _LOADED.update(model=model, backend=backend)
    return model, backend


def _import(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


# Eight query heads per two KV heads: SnapKV's selection needs 4 * 8 >= its 32-token window.
CONFIG = dict(
    block_size=4096,
    n_layer=3,
    n_head=8,
    n_local_heads=2,
    dim=128,
    intermediate_size=96,
    vocab_size=97,
    rope_base=10000.0,
    qkv_bias=True,
    norm_eps=1e-6,
)


def make_model(seed=7):
    model_module, _ = load()
    torch.manual_seed(seed)
    model = model_module.Transformer(model_module.ModelArgs(**CONFIG))
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, model_module.RMSNorm):
                module.weight.uniform_(0.5, 1.5)
    return model.to(torch.bfloat16).eval()


def setup_caches(engine, max_batch_size, max_seq_length, draft_budget=0, window_size=32):
    """MagicDec's ``setup_caches`` with the stand-in kernels."""
    import flashinfer

    model_module, _ = load()
    page = 128
    engine.max_length, engine.batch_size, engine.page_size = max_seq_length, max_batch_size, page
    max_num_pages = max_batch_size * max_seq_length // page
    if max_num_pages * page < max_batch_size * max_seq_length:
        max_num_pages += max_batch_size
    engine.max_num_pages, engine.max_num_pages_per_request = (
        max_num_pages,
        max_num_pages // max_batch_size,
    )

    def int32(values):
        return values.to(torch.int32)

    engine.cachelens = int32(torch.zeros(max_batch_size))
    engine.num_pages_per_request = int32(torch.zeros(max_batch_size))
    engine.qo_indptr = int32(torch.arange(max_batch_size + 1))
    engine.paged_kv_indptr = int32(torch.arange(max_batch_size + 1))
    engine.paged_kv_indices = int32(torch.empty(max_num_pages))
    engine.paged_kv_last_page_len = int32(torch.zeros(max_batch_size))
    engine.decode_buffer = engine.prefill_buffer = engine.draft_buffer = torch.empty(16)
    engine.decode_wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
        None,
        "NHD",
        use_cuda_graph=True,
        qo_indptr_buf=engine.qo_indptr,
        paged_kv_indptr_buf=engine.paged_kv_indptr,
        paged_kv_indices_buf=engine.paged_kv_indices,
        paged_kv_last_page_len_buf=engine.paged_kv_last_page_len,
    )
    engine.prefill_wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(None, "NHD")
    if engine.is_spec:
        draft_pages = draft_budget // page + 1
        engine.draft_budget = draft_budget
        engine.draft_cachelens = int32(torch.zeros(max_batch_size))
        engine.draft_num_pages = draft_pages * max_batch_size
        engine.draft_paged_kv_indptr = int32(torch.arange(max_batch_size + 1) * draft_pages)
        engine.draft_paged_kv_indices = int32(torch.arange(engine.draft_num_pages))
        engine.draft_paged_kv_last_page_len = int32(torch.ones(max_batch_size))
        engine.draft_wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
            None,
            "NHD",
            use_cuda_graph=True,
            qo_indptr_buf=engine.qo_indptr,
            paged_kv_indptr_buf=engine.draft_paged_kv_indptr,
            paged_kv_indices_buf=engine.draft_paged_kv_indices,
            paged_kv_last_page_len_buf=engine.draft_paged_kv_last_page_len,
        )
    config = engine.model.config

    def rope(q, k, indptr, offsets):
        return apply_rope(
            q, k, indptr, offsets, rope_scale=config.scaling_factor, rope_theta=config.rope_base
        )

    for block in engine.model.layers:
        attention = block.attention
        attention.kv_cache = model_module.KVCache(
            max_num_pages,
            page,
            config.n_local_heads,
            config.dim // config.n_head,
            torch.bfloat16,
            engine.is_spec,
            engine.draft_num_pages if engine.is_spec else 0,
        )
        attention.attn_decode = lambda q, kv: engine.decode_wrapper.run(q, kv)
        attention.attn_prefill = lambda q, kv: engine.prefill_wrapper.run(q, kv)
        attention.rope = rope
        if engine.is_spec:
            attention.attn_draft = lambda q, kv: engine.draft_wrapper.run(q, kv)
            attention.is_spec = True
            attention.draft_budget, attention.window_size = draft_budget, window_size
            attention.pooling, attention.kernel_size = "avgpool", 5


def make_engine(*, spec=True, batch=2, capacity=512, budget=129, seed=7, streamed=None):
    """An LMBackend on CPU; ``streamed`` builds it for streamed prefill with that draft
    allocation (``lckv.streamed_prefill``)."""
    _, backend = load()
    engine = backend.LMBackend(
        dtype=torch.bfloat16, device="cpu", dec_len=1, **({"draft_dec_len": 1} if spec else {})
    )
    engine.model = make_model(seed)
    budget = budget if spec else 0

    def setup():
        # MagicDec's setup_caches runs in inference mode, so its tensors are inference tensors.
        with torch.inference_mode():
            setup_caches(engine, batch, capacity, budget)

    if streamed is None:
        setup()
    else:
        from lckv.streamed_prefill import build_streamed_engine

        build_streamed_engine(engine, setup, draft_allocation=streamed)
    return engine


def prompts(batch=2, length=288, seed=11, vocab=97):
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(1, vocab, (batch, length), generator=generator).tolist()
