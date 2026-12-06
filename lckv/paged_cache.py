"""Per-request page tables for MagicDec's target and draft caches.

MagicDec reserves a run of 128-token pages for each request but only ever writes into
the last page of the prompt, so a request cannot grow past that page, and nothing is
rolled back when drafted tokens are rejected. ``PagedCache`` rebuilds the page tables
from each request's logical length before every engine call, so requests grow into their
reserved pages, and ``commit`` moves the lengths back to the tokens that were kept.

The draft cache holds ``draft_budget`` SnapKV-selected prompt tokens followed by every
token past the prompt, so after prefill it is regrown with room for the whole output.
A request's physical draft length is ``draft_budget + (logical length - prompt length)``.
"""

from __future__ import annotations

PAGE = 128


def draft_wrapper(engine, capacity):
    """A FlashInfer wrapper for the regrown draft cache, with its own CUDA-graph buffers."""
    import flashinfer
    import torch

    def int32(values):
        return values.to(dtype=torch.int32, device=engine.device)

    batch = engine.batch_size
    return flashinfer.BatchPrefillWithPagedKVCacheWrapper(
        engine.draft_buffer,
        "NHD",
        use_cuda_graph=True,
        qo_indptr_buf=int32(torch.arange(batch + 1)),
        paged_kv_indptr_buf=int32(torch.zeros(batch + 1)),
        paged_kv_indices_buf=int32(torch.zeros(capacity)),
        paged_kv_last_page_len_buf=int32(torch.ones(batch)),
    )


class PagedCache:
    """Page tables of one engine; installs itself as the engine's pre-call planner.

    For an engine built for streamed prefill (``lckv.streamed_prefill``) its
    ``draft_allocation`` applies: ``late`` regrows the draft cache after prefill,
    ``early`` allocates the regrown storage before prefill, and ``direct`` has SnapKV
    write straight into it.
    """

    def __init__(self, engine):
        import torch

        self.torch, self.engine = torch, engine
        streamed = getattr(engine, "streamed_geometry", None)
        self.draft_allocation = streamed.draft_allocation if streamed else "late"
        self.prefix = None
        self.draft_stride = None
        self._early_draft = []
        spec = engine.is_spec
        self.original_draft = (
            [layer.attention.kv_cache.draft_cache for layer in engine.model.layers]
            if spec and self.draft_allocation != "direct"
            else []
        )
        self.original_wrapper = getattr(engine, "draft_wrapper", None)
        engine.pre_decode = lambda dec_len: self._prepare("decode", dec_len)
        engine.pre_verify = lambda dec_len: self._prepare("verify", dec_len)
        if spec:
            engine.pre_spec = lambda dec_len: self._prepare("draft", dec_len)

    # Lengths and tables -------------------------------------------------------

    def lengths(self, draft=False):
        return getattr(self.engine, "draft_cachelens" if draft else "cachelens").tolist()

    def physical(self, logical, draft=False):
        if not draft:
            return list(logical)
        budget = self.engine.draft_budget
        return [budget + n - p for n, p in zip(logical, self.prefix, strict=True)]

    def table(self, lengths, draft=False):
        """Page table for rows of the given physical lengths."""
        engine = self.engine
        stride = self.draft_stride if draft else engine.max_num_pages_per_request
        if any(n < 1 or n > stride * PAGE for n in lengths):
            raise ValueError("a request outgrew the pages reserved for it")
        pages = [(n + PAGE - 1) // PAGE for n in lengths]
        indptr, indices = [0], []
        for row, count in enumerate(pages):
            indices.extend(range(row * stride, row * stride + count))
            indptr.append(len(indices))
        return {
            "num_pages_per_request": pages,
            "paged_kv_indptr": indptr,
            "paged_kv_indices": indices,
            "paged_kv_last_page_len": [(n - 1) % PAGE + 1 for n in lengths],
        }

    def write(self, name, values):
        """Copy into the engine's tensor when the shape allows, so aliases stay valid."""
        current = getattr(self.engine, name, None)
        tensor = self.torch.tensor(values, dtype=self.torch.int32, device=self.engine.device)
        if current is not None and current.shape == tensor.shape:
            current.copy_(tensor)
        else:
            setattr(self.engine, name, tensor)

    def set_table(self, lengths, draft=False):
        for name, values in self.table(lengths, draft).items():
            self.write(("draft_" if draft else "") + name, values)

    def set_lengths(self, lengths):
        """Set every row's logical length (target and draft) and rebuild both tables."""
        with self.torch.inference_mode():
            self.write("cachelens", lengths)
            self.set_table(lengths)
            if self.engine.is_spec:
                self.write("draft_cachelens", lengths)
                self.set_table(self.physical(lengths, True), True)

    def snapshot(self):
        state = {"cachelens": self.lengths()}
        if self.engine.is_spec:
            state["draft_cachelens"] = self.lengths(draft=True)
        return state

    # Prefill ------------------------------------------------------------------

    def before_prefill(self):
        """Put back MagicDec's own draft storage, which native prefill writes into."""
        self.prefix = None
        self._early_draft.clear()
        if not self.engine.is_spec:
            return
        with self.torch.inference_mode():
            for layer, original in zip(self.engine.model.layers, self.original_draft):
                layer.attention.kv_cache.draft_cache = original
            self.engine.draft_wrapper = self.original_wrapper

    def _grown_stride(self, prompt_lengths):
        engine = self.engine
        return (engine.draft_budget + engine.max_length - min(prompt_lengths) + PAGE - 1) // PAGE

    def prepare_streamed_draft(self, prompt_lengths):
        """Allocate the regrown draft storage before a streamed prefill (early, direct)."""
        if self.draft_allocation == "late":
            return
        engine = self.engine
        self.draft_stride = self._grown_stride(prompt_lengths)
        geometry = engine.streamed_geometry
        shape = (engine.batch_size * self.draft_stride, *geometry.shape[1:])
        with self.torch.inference_mode():
            for layer in engine.model.layers:
                cache = layer.attention.kv_cache
                if self.draft_allocation == "early":
                    self._early_draft.append(cache.draft_cache.new_zeros(shape))
                elif cache.draft_cache is None or tuple(cache.draft_cache.shape) != shape:
                    cache.draft_cache = None
                    cache.draft_cache = self.torch.zeros(
                        shape, dtype=geometry.dtype, device=geometry.device
                    )

    def check_prompts(self, prompt_lengths):
        """MagicDec runs SnapKV only in a short last prefill chunk, and writes a draft cache
        of ``128 k + 1`` tokens; other lengths silently leave the draft cache empty or
        out of step with the page tables."""
        engine, length = self.engine, prompt_lengths[0]
        if any(n != length for n in prompt_lengths) or length > engine.max_length:
            raise ValueError("prompts must have equal lengths within the cache capacity")
        if engine.is_spec and (
            length % PAGE != 32
            or engine.draft_budget % PAGE != 1
            or not engine.draft_budget <= length
        ):
            raise ValueError(
                "speculation needs prompts of 128 k + 32 tokens and a draft budget of "
                "128 k + 1 tokens, at most the prompt length"
            )

    def after_prefill(self, prompt_lengths):
        """Record the prompt lengths and regrow the draft cache for the whole output."""
        engine = self.engine
        self.check_prompts(prompt_lengths)
        self.prefix = list(prompt_lengths)
        with self.torch.inference_mode():
            if engine.is_spec:
                self.draft_stride = self._grown_stride(prompt_lengths)
                old_stride = engine.draft_num_pages // engine.batch_size
                for index, (layer, original) in enumerate(
                    zip(engine.model.layers, self.original_draft)
                ):
                    if self.draft_allocation == "early":
                        grown = self._early_draft[index]
                    else:
                        shape = (engine.batch_size * self.draft_stride, *original.shape[1:])
                        grown = original.new_zeros(shape)
                    for row in range(engine.batch_size):
                        start = row * self.draft_stride
                        grown[start : start + old_stride].copy_(
                            original[row * old_stride : (row + 1) * old_stride]
                        )
                    layer.attention.kv_cache.draft_cache = grown
                self._early_draft.clear()
                engine.draft_wrapper = draft_wrapper(engine, engine.batch_size * self.draft_stride)
                self.set_table([engine.draft_budget] * engine.batch_size, draft=True)
            self.set_table(prompt_lengths)

    # Engine calls -------------------------------------------------------------

    def _prepare(self, operation, dec_len):
        """Replaces MagicDec's pre_decode / pre_spec / pre_verify."""
        engine = self.engine
        draft = operation == "draft"
        logical = self.lengths(draft)
        self.set_table(self.physical([n + dec_len for n in logical], draft), draft)
        if operation == "verify":
            # Verification also appends the target's KV to the draft cache.
            final = [n + 1 for n in self.lengths(draft=True)]
            self.set_table(self.physical(final, True), True)
            engine.draft_cachelens.add_(1)
        wrapper = engine.draft_wrapper if draft else engine.decode_wrapper
        self.plan(wrapper, engine.qo_indptr * dec_len, draft)

    def plan(self, wrapper, qo_indptr, draft=False):
        """Plan ``wrapper`` over the current target (or draft) page table."""
        engine = self.engine
        prefix = "draft_" if draft else ""
        config = engine.model.config
        wrapper.plan(
            qo_indptr=qo_indptr,
            paged_kv_indptr=getattr(engine, prefix + "paged_kv_indptr"),
            paged_kv_indices=getattr(engine, prefix + "paged_kv_indices"),
            paged_kv_last_page_len=getattr(engine, prefix + "paged_kv_last_page_len"),
            num_qo_heads=config.n_head,
            num_kv_heads=config.n_local_heads,
            head_dim=config.head_dim,
            page_size=PAGE,
            q_data_type=engine.dtype,
            causal=True,
        )

    def commit(self, before, counts):
        """Keep ``counts[r]`` of the tokens row ``r`` appended since ``before``."""
        self.set_lengths([n + c for n, c in zip(before["cachelens"], counts, strict=True)])


class StableDraftPagedCache(PagedCache):
    """Keeps the same draft cache tensors and wrapper across prefills.

    ``torch.compile`` guards on the identity of each layer's draft cache buffer, so
    regrowing it into a new tensor at every prefill recompiles speculation every time.
    This copies the regrown cache into the tensors kept from the first prefill instead.
    """

    def __init__(self, engine):
        super().__init__(engine)
        self._kept_draft = None
        self._kept_wrappers = {}

    def after_prefill(self, prompt_lengths):
        super().after_prefill(prompt_lengths)
        engine = self.engine
        if not engine.is_spec or self.draft_allocation != "late":
            return
        caches = [layer.attention.kv_cache for layer in engine.model.layers]
        fresh = [cache.draft_cache for cache in caches]
        kept = self._kept_draft
        if kept is not None and all(k.shape == f.shape for k, f in zip(kept, fresh)):
            with self.torch.inference_mode():
                for cache, keep, new in zip(caches, kept, fresh):
                    keep.copy_(new)
                    cache.draft_cache = keep
        else:
            self._kept_draft = fresh
        capacity = engine.batch_size * self.draft_stride
        engine.draft_wrapper = self._kept_wrappers.setdefault(capacity, engine.draft_wrapper)
