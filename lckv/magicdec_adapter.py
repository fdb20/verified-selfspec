"""Prefill, draft, verify and commit over a MagicDec engine with paged caches."""

from __future__ import annotations

from contextlib import ExitStack

from lckv.paged_cache import PagedCache, StableDraftPagedCache

VERIFIERS = ("fast", "exact")


class MagicDecAdapter:
    """Token-level interface to one engine; every call takes and returns Python lists.

    ``verifier="fast"`` is MagicDec's verify call: all drafted positions of a request in
    one batched call. ``verifier="exact"`` runs the same call with every projection,
    norm and attention evaluated in the shapes of a decode step (``lckv.canonical_projections``,
    ``lckv.canonical_attention``), so the width of the verify call no longer changes the
    rounding; on GPU it gave the full-KV tokens in all 24 test cases of the report.
    """

    def __init__(self, engine, *, verifier="fast", stable_draft=False):
        import torch

        if verifier not in VERIFIERS:
            raise ValueError(f"verifier must be one of {VERIFIERS}")
        self.torch, self.engine, self.verifier = torch, engine, verifier
        cache = StableDraftPagedCache if stable_draft else PagedCache
        self.pages = cache(engine)

    def _ids(self, rows):
        return self.torch.tensor(rows, dtype=self.torch.long, device=self.engine.device)

    def snapshot(self):
        return self.pages.snapshot()

    def prefill(self, prompts):
        """Prefill equal-length prompts; returns each request's first output token."""
        self.pages.check_prompts([len(prompt) for prompt in prompts])
        self.pages.before_prefill()
        first = self.engine.encode(self._ids(prompts))[:, -1].tolist()
        self.pages.after_prefill([len(prompt) for prompt in prompts])
        return first

    def decode(self, pending):
        """One full-KV step (non-speculative engine)."""
        return self.engine.inference(self._ids([[t] for t in pending]))[:, 0].tolist()

    def draft(self, pending):
        """One draft step from the compressed cache."""
        return self.engine.speculate(self._ids([[t] for t in pending]))[:, 0].tolist()

    def verify(self, inputs):
        """Target predictions for each request's pending token plus its drafts."""
        ids = self._ids(inputs)
        with ExitStack() as stack:
            if self.verifier == "exact":
                from lckv.canonical_attention import per_query_attention
                from lckv.canonical_projections import tokenwise_projections

                width = ids.shape[1]
                stack.enter_context(tokenwise_projections(self.engine, width))
                stack.enter_context(per_query_attention(self.engine, width))
            return self.engine.verify(ids).tolist()

    def commit(self, before, counts):
        """Keep ``counts[r]`` of the tokens row ``r`` appended since ``before``."""
        self.pages.commit(before, counts)
