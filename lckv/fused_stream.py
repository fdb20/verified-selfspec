"""Admission backends for continuous batching (``lckv.stage3_stream.run_stream``).

A backend admits a new request into a free slot with ``begin(slot, document)`` and reports
the slots whose prefill has finished, with their first output token, from ``ready()``.

- ``StallingAdmission`` prefills the whole prompt between rounds, so every running
  request waits for it. When every slot is waiting, as at a cold start, the prompts go
  through one batched prefill.
- ``FusedAdmission`` starts the prompt between rounds and then sends one chunk per round
  inside the verify call (``lckv.fused_admission``), so the running requests keep decoding.

``lckv.full_kv_fused`` has the same two backends for full-KV decoding.
"""

from __future__ import annotations

import torch

from lckv.fused_admission import WINDOW, begin_cooking, finish_cooking, settle_cooking
from lckv.ragged_verify import verify_ragged

# Engine fields that describe the batch; rebound to a batch of one by ``prefill_slot``.
BATCH_FIELDS = (
    "batch_size",
    "max_num_pages",
    "cachelens",
    "qo_indptr",
    "num_pages_per_request",
    "paged_kv_indptr",
    "paged_kv_indices",
    "paged_kv_last_page_len",
    "draft_num_pages",
    "draft_cachelens",
    "draft_paged_kv_indptr",
    "draft_paged_kv_indices",
    "draft_paged_kv_last_page_len",
)


def init_slots(adapter, prefix):
    """Set up every slot for prompts of length ``prefix``, without running the model.

    The slots hold nothing valid; each admission overwrites its slot before it emits.
    """
    engine, pages = adapter.engine, adapter.pages
    lengths = [prefix] * engine.batch_size
    with torch.inference_mode():
        pages.before_prefill()
        pages.write("cachelens", lengths)
        if engine.is_spec:
            pages.write("draft_cachelens", lengths)
        pages.after_prefill(lengths)
        # MagicDec's decode wrapper uses these engine tensors as its CUDA-graph buffers,
        # and planning copies into them: without fresh tensors, planning a verify of
        # width 4 would multiply engine.qo_indptr by 4 in place. A native prefill
        # replaces them (clear_kv); here nothing has, so do it explicitly.
        engine.qo_indptr = torch.arange(
            engine.batch_size + 1, dtype=torch.int32, device=engine.device
        )
        engine.paged_kv_indptr = engine.paged_kv_indptr.clone()
        engine.paged_kv_last_page_len = engine.paged_kv_last_page_len.clone()


def prefill_slot(adapter, slot, prompt):
    """Prefill one slot with MagicDec's own prefill; returns the first output token.

    The native prefill clears and fills the whole batch, so for this call the engine sees
    a batch of one: its batch fields and each layer's caches are bound to this slot's
    pages and put back afterwards. Other slots are not touched.
    """
    engine, pages = adapter.engine, adapter.pages
    if len(prompt) != pages.prefix[slot]:
        raise ValueError("the prompt must have the length the slot was set up for")
    stride = engine.max_num_pages_per_request
    draft_pages = engine.draft_budget // engine.page_size + 1 if engine.is_spec else 0
    caches = [layer.attention.kv_cache for layer in engine.model.layers]
    saved_fields = {name: getattr(engine, name) for name in BATCH_FIELDS if hasattr(engine, name)}
    saved_target = [cache.kv_cache for cache in caches]
    saved_draft = [cache.draft_cache for cache in caches] if engine.is_spec else []
    lengths = pages.lengths()
    lengths[slot] = len(prompt)
    with torch.inference_mode():
        try:
            engine.batch_size, engine.max_num_pages = 1, stride
            engine.cachelens = torch.zeros(1, dtype=torch.int32, device=engine.device)
            for cache, target in zip(caches, saved_target):
                cache.kv_cache = target[slot * stride : (slot + 1) * stride]
            if engine.is_spec:
                # SnapKV writes the row's selection into MagicDec's own draft storage.
                engine.draft_num_pages = draft_pages
                engine.draft_cachelens = torch.zeros_like(engine.cachelens)
                for cache, original in zip(caches, pages.original_draft):
                    cache.draft_cache = original[slot * draft_pages : (slot + 1) * draft_pages]
            ids = torch.tensor([prompt], dtype=torch.long, device=engine.device)
            first = engine.encode(ids)[0, -1].item()
        finally:
            for cache, target in zip(caches, saved_target):
                cache.kv_cache = target
            for cache, draft in zip(caches, saved_draft):
                cache.draft_cache = draft
            for name, value in saved_fields.items():
                setattr(engine, name, value)
        if engine.is_spec:
            start = slot * pages.draft_stride
            for cache, original in zip(caches, pages.original_draft):
                cache.draft_cache[start : start + draft_pages].copy_(
                    original[slot * draft_pages : (slot + 1) * draft_pages]
                )
        pages.set_lengths(lengths)
    return first


class StallingAdmission:
    """Each round is MagicDec's fixed-shape call, so once the queue is empty it still
    computes the slots whose request has finished; the fused backends' ragged calls skip
    them. ``run_stream``'s ``work["idle_row_rounds"]`` says how often that happens."""

    def __init__(self, adapter, prompts):
        self.adapter, self.prompts = adapter, prompts
        self.queued = []
        self.calls = {"batched_prefills": 0, "slot_prefills": 0}

    def snapshot(self):
        return self.adapter.snapshot()

    def draft(self, pending):
        return self.adapter.draft(pending)

    def begin(self, slot, document):
        self.queued.append((slot, document))

    def ready(self):
        queued, self.queued = self.queued, []
        batch = self.adapter.engine.batch_size
        if len(queued) == batch > 1:
            documents = dict(queued)
            first = self.adapter.prefill([self.prompts[documents[s]] for s in range(batch)])
            self.calls["batched_prefills"] += 1
            return dict(enumerate(first))
        ready = {}
        for slot, document in queued:
            ready[slot] = prefill_slot(self.adapter, slot, self.prompts[document])
            self.calls["slot_prefills"] += 1
        return ready

    def verify(self, inputs, *, idle=()):
        return self.adapter.verify(inputs)

    def commit(self, before, counts):
        self.adapter.commit(before, counts)


class FusedAdmission:
    """Chunks of a new prompt ride in the verify calls of the running requests' rounds.

    The first chunk goes in between rounds (``begin_cooking``); every later one in a
    round's verify call; the last ``WINDOW`` tokens between rounds (``finish_cooking``).
    Every prompt must have the length the slots were set up for, and ``chunk`` must fit
    in the draft-cache room past the prompt.
    """

    def __init__(self, adapter, prompts, *, chunk):
        self.adapter, self.prompts, self.chunk = adapter, prompts, chunk
        self.prompt_length = adapter.pages.prefix[0]
        if any(len(prompt) != self.prompt_length for prompt in prompts.values()):
            raise ValueError("every prompt must have the length the slots were set up for")
        self.body = self.prompt_length - WINDOW
        self.cooking = {}  # slot -> {"document", "cursor"}
        self.chunks = {}  # tokens each cooking slot carries in this round
        self.last = {}  # each cooking slot's last prediction in this round
        self.first = {}  # slots that finished cooking -> first output token
        self.calls = {"begin": 0, "fused_chunks": 0, "finish": 0}

    def snapshot(self):
        return self.adapter.snapshot()

    def draft(self, pending):
        return self.adapter.draft(pending)

    def begin(self, slot, document):
        length = min(self.chunk, self.body)
        predictions = begin_cooking(self.adapter, slot, self.prompts[document][:length])
        self.calls["begin"] += 1
        self.cooking[slot] = {"document": document, "cursor": length}
        self._advance(slot, predictions[-1])

    def _advance(self, slot, last_prediction):
        """Finish the slot's prefill once only the SnapKV window is left."""
        state = self.cooking[slot]
        if state["cursor"] == self.body:
            window = self.prompts[state["document"]][self.body :]
            self.first[slot] = finish_cooking(self.adapter, slot, window)
            self.calls["finish"] += 1
            del self.cooking[slot]

    def ready(self):
        ready, self.first = self.first, {}
        return ready

    def next_chunk(self, slot, size, skip=0):
        state = self.cooking[slot]
        start = state["cursor"] + skip
        return self.prompts[state["document"]][start : min(start + size, self.body)]

    def verify(self, inputs, *, idle=()):
        rows = [list(row) for row in inputs]
        for slot in idle:
            rows[slot] = []
        self.chunks = {}
        for slot in self.cooking:
            rows[slot] = self.next_chunk(slot, self.chunk, self.cooked(slot))
            if rows[slot]:
                self.chunks[slot] = len(rows[slot])
        self.calls["fused_chunks"] += len(self.chunks)
        predictions = self.forward(rows, cooking=tuple(self.chunks))
        self.last = {slot: predictions[slot][-1] for slot in self.chunks}
        return predictions

    def forward(self, rows, *, cooking):
        return verify_ragged(self.adapter, rows, cooking=cooking)

    def cooked(self, slot):
        """Tokens of the slot's prompt already sent earlier in this round."""
        return 0

    def commit(self, before, counts):
        counts = list(counts)
        totals = {slot: self.cooked(slot) + self.chunks.get(slot, 0) for slot in self.cooking}
        totals = {slot: total for slot, total in totals.items() if total}
        for slot, total in totals.items():
            counts[slot] = total
        self.adapter.commit(before, counts)
        if totals:
            settle_cooking(self.adapter, *totals)
        self.end_round()
        for slot, total in totals.items():
            self.cooking[slot]["cursor"] += total
            self._advance(slot, self.last.get(slot))
        self.chunks, self.last = {}, {}

    def end_round(self):
        pass
