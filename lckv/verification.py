"""Greedy acceptance rule for one speculative round."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class RoundResult:
    emitted_tokens: tuple[int, ...]
    accepted_draft_count: int
    finished: bool


def verify_greedy(draft_tokens, target_tokens, *, eos_token_ids=(), max_new_tokens=None):
    """Accept the longest prefix of the draft that matches the target, then one more token.

    ``target_tokens[i]`` is the target's greedy prediction after the prefix plus
    ``draft_tokens[:i]``, so it has one more entry than the draft. At the first mismatch
    the target's token replaces the draft's; if every draft token matches, the last
    prediction is a bonus token. Emission stops after an EOS token or once
    ``max_new_tokens`` (the request's remaining budget) tokens are out.
    """
    draft, target = tuple(draft_tokens), tuple(target_tokens)
    if len(target) != len(draft) + 1:
        raise ValueError("target_tokens must have one more entry than draft_tokens")
    if max_new_tokens == 0:
        return RoundResult((), 0, True)
    eos = frozenset(eos_token_ids)
    emitted, accepted = [], 0
    for index, token in enumerate(target):
        matches = index < len(draft) and draft[index] == token
        emitted.append(token)
        accepted += matches
        finished = token in eos or len(emitted) == max_new_tokens
        if finished or not matches:
            return RoundResult(tuple(emitted), accepted, finished)
    raise AssertionError("unreachable: the last target token never matches a draft token")
