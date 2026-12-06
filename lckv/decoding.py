"""Decode a fixed batch with full KV or with self-speculation.

The backend is a ``MagicDecAdapter`` (or anything with its methods). The batch is
static: a finished request keeps its slot and commits nothing until every request is
done. The prefill's token counts toward ``max_new_tokens``. ``on_finish(row, tokens)``
is called once per request when it finishes.
"""

from __future__ import annotations

from lckv.verification import verify_greedy


class _Batch:
    def __init__(self, backend, prompts, max_new_tokens, eos_token_ids, on_finish):
        self.eos, self.on_finish = set(eos_token_ids), on_finish
        n = len(prompts)
        self.budgets = [max_new_tokens] * n if isinstance(max_new_tokens, int) else max_new_tokens
        self.outputs = [[token] for token in backend.prefill(prompts)]
        self.reasons = [None] * n
        self.update(range(n))

    def update(self, rows):
        for i in rows:
            tokens = self.outputs[i]
            if tokens[-1] in self.eos:
                self.reasons[i] = "eos"
            elif len(tokens) >= self.budgets[i]:
                self.reasons[i] = "length"
            if self.reasons[i] and self.on_finish:
                self.on_finish(i, len(tokens))

    def active(self):
        return [reason is None for reason in self.reasons]

    def pending(self):
        return [row[-1] for row in self.outputs]


def decode_full(backend, prompts, *, max_new_tokens, eos_token_ids=(), on_finish=None):
    """Greedy decoding with the full cache, one token per step."""
    batch = _Batch(backend, prompts, max_new_tokens, eos_token_ids, on_finish)
    steps = 0
    while not all(batch.reasons):
        active = batch.active()
        before = backend.snapshot()
        for i, token in enumerate(backend.decode(batch.pending())):
            if active[i]:
                batch.outputs[i].append(token)
        backend.commit(before, [int(a) for a in active])
        batch.update(i for i, a in enumerate(active) if a)
        steps += 1
    return {"mode": "full", "token_ids": batch.outputs, "termination": batch.reasons,
            "steps": steps}  # fmt: skip


def decode_speculative(backend, prompts, *, gamma, max_new_tokens, eos_token_ids=(),
                       on_finish=None):  # fmt: skip
    """Draft ``gamma`` tokens from the compressed cache, verify them with the full cache.

    A round drafts ``min(gamma, largest remaining budget - 1)`` tokens for every request,
    verifies them in one call, keeps each request's accepted tokens plus one target
    token, and rolls the caches back over the rest. ``rounds`` records each round's draft
    length and, per request, the tokens it kept and how many drafts it accepted.
    """
    batch = _Batch(backend, prompts, max_new_tokens, eos_token_ids, on_finish)
    rounds = []
    while not all(batch.reasons):
        active = batch.active()
        remaining = [limit - len(row) for limit, row in zip(batch.budgets, batch.outputs)]
        width = min(gamma, max(r for r, a in zip(remaining, active) if a) - 1)
        before = backend.snapshot()
        inputs = [[token] for token in batch.pending()]
        following = batch.pending()
        for _ in range(width):
            following = backend.draft(following)
            for row, token in zip(inputs, following, strict=True):
                row.append(token)
        counts, accepted = [], []
        for i, predictions in enumerate(backend.verify(inputs)):
            result = verify_greedy(
                inputs[i][1:],
                predictions,
                eos_token_ids=batch.eos,
                max_new_tokens=remaining[i] if active[i] else 0,
            )
            if active[i]:
                batch.outputs[i].extend(result.emitted_tokens)
            counts.append(len(result.emitted_tokens))
            accepted.append(result.accepted_draft_count)
        backend.commit(before, counts)
        batch.update(i for i, a in enumerate(active) if a)
        rounds.append([width, counts, accepted])
    return {
        "mode": "speculative",
        "gamma": gamma,
        "token_ids": batch.outputs,
        "termination": batch.reasons,
        "rounds": rounds,
    }
