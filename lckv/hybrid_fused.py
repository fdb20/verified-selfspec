"""Copy and hybrid drafters: proposals from the prompt instead of the draft model.

The copy drafter is prompt lookup decoding. It indexes the prompt's n-grams once, finds
the longest suffix (up to ``N_MAX`` tokens) of a request's text that occurred earlier in
its prompt or its output, and proposes the tokens that followed. A copy round has no draft
calls: each request proposes its own match, of any length, and the round is one ragged
verify call.

The switch hybrid makes a copy round when every request near the slowest one has a match
of at least ``k`` tokens, and otherwise a model round with ``gamma`` draft calls.

``lckv.stage3_stream.run_stream`` runs the rounds; this module has the index, the drafter
settings and the backend that makes room in the draft cache for copied proposals.
"""

from __future__ import annotations

import torch

from lckv.fused_stream import FusedAdmission

N_MAX = 8  # longest suffix looked up
CAP = 16  # longest proposal kept in the index
MAX_WIDTH = 15  # longest proposal verified

DRAFTERS = {
    "model_g1": {"kind": "model", "gamma": 1},
    "model_g3": {"kind": "model", "gamma": 3},
    "model_g5": {"kind": "model", "gamma": 5},
    "model_g7": {"kind": "model", "gamma": 7},
    "copy_w15": {"kind": "copy", "n_min": 2, "width": 15},
    "hybrid_switch": {"kind": "switch", "k": 2, "slack": 8, "q": 1.0, "gamma": 1, "width": 15},
}


class PromptBase:
    """n-gram index over one prompt: the latest start of every n-gram, for each n."""

    def __init__(self, prompt, *, n_min=2, n_max=N_MAX, cap=CAP):
        self.prompt, self.plen = tuple(prompt), len(prompt)
        self.n_min, self.n_max, self.cap = n_min, n_max, cap
        self.last = {n: {} for n in range(n_min, n_max + 1)}
        for end in range(1, self.plen + 1):
            for n, table in self.last.items():
                if end >= n:
                    table[self.prompt[end - n : end]] = end - n


class FastCopyState:
    """One request's lookup: the prompt's index plus an index of its own output so far."""

    def __init__(self, base: PromptBase, first_token: int):
        self.base, self.out = base, [first_token]
        self.delta = {n: {} for n in range(base.n_min, base.n_max + 1)}

    def _slice(self, start: int, stop: int) -> list[int]:
        plen = self.base.plen
        if stop <= plen:
            return list(self.base.prompt[start:stop])
        if start >= plen:
            return self.out[start - plen : stop - plen]
        return list(self.base.prompt[start:]) + self.out[: stop - plen]

    def _tail(self, end: int, n: int) -> tuple[int, ...]:
        plen, start = self.base.plen, end - n
        if end <= plen:
            return self.base.prompt[start:end]
        if start >= plen:
            return tuple(self.out[start - plen : end - plen])
        return self.base.prompt[start:] + tuple(self.out[: end - plen])

    def extend(self, tokens):
        for tok in tokens:
            self.out.append(tok)
            end = self.base.plen + len(self.out) - 1
            for n, table in self.delta.items():
                if end >= n:
                    table[self._tail(end, n)] = end - n

    def lookup(self, n_min=2):
        lo, end = max(n_min, self.base.n_min), self.base.plen + len(self.out)
        for n in range(min(self.base.n_max, end - 1), lo - 1, -1):
            key = self._tail(end, n)
            start = self.delta[n].get(key)
            if start is None:
                start = self.base.last[n].get(key)
            if start is not None:
                return n, self._slice(start + n, min(end, start + n + self.base.cap))
        return 0, []


def prompt_bases(prompts, *, n_min=2):
    """One index per document, built before timing (about a second per 32K prompt)."""
    return {name: PromptBase(prompt, n_min=n_min) for name, prompt in prompts.items()}


def advance_draft_slots(adapter, counts):
    """Advance request ``r``'s draft length by ``counts[r]``, as that many draft calls
    would, without running them. Verification needs a live request's draft cache to be
    ``width - 1`` tokens ahead; the verify call then overwrites those slots."""
    pages = adapter.pages
    final = [n + k for n, k in zip(pages.lengths(), counts, strict=True)]
    with torch.inference_mode():
        pages.write("draft_cachelens", final)
        pages.set_table(pages.physical(final, draft=True), draft=True)


class CopyFusedAdmission(FusedAdmission):
    def advance(self, counts):
        if any(counts):
            advance_draft_slots(self.adapter, counts)
