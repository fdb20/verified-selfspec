"""Continuous batching: the serving round loop.

MagicDec decodes one static batch to completion. Here every slot of the batch holds its
own request, and a slot whose request finishes takes the next one from the queue between
rounds (``static=True`` waits until the whole batch has finished instead). How a new
request is prefilled is up to the backend (``lckv.fused_stream``, ``lckv.full_kv_fused``).

A round drafts proposals for every running request, verifies them in one call and keeps
each request's accepted prefix plus one target token (``lckv.verification``). The drafter
decides what a round proposes:

- ``model``: ``gamma`` draft calls from the compressed cache (``gamma=0`` is plain
  decoding, one token per round);
- ``copy``: prompt lookup (``lckv.hybrid_fused``), no draft calls;
- ``switch``: a copy round when every request close to the slowest has a match of at
  least ``k`` tokens, otherwise a model round.

The draft length is cut so no request can pass its output limit. Outputs are the target
model's greedy tokens whatever the drafter or the admission policy.
"""

from __future__ import annotations

from collections import deque

from lckv.hybrid_fused import FastCopyState
from lckv.verification import verify_greedy


def _round_kind(drafter, slots, live, matches):
    kind = drafter["kind"]
    if not live:
        return "cook"  # only cooking requests: one call, no drafts
    if kind != "switch":
        return kind
    lag = min(len(slots[s]["token_ids"]) for s in live)
    watched = [s for s in live if len(slots[s]["token_ids"]) - lag <= drafter["slack"]]
    hits = sum(matches[s][0] >= drafter["k"] for s in watched)
    return "copy" if hits / len(watched) >= drafter["q"] else "model"


def run_stream(
    backend,
    documents,
    *,
    capacity,
    drafter,
    max_new_tokens,
    eos_token_ids=(),
    bases=None,
    static=False,
):
    """Serve every request in ``documents`` (document names, in arrival order).

    ``max_new_tokens`` is one limit or one per request; a request's first token, from its
    prefill, counts toward it. ``bases`` maps each document to its prompt index
    (``hybrid_fused.prompt_bases``), needed by the copy and switch drafters.

    Returns per-request records, and per round the draft length, each running request's
    emitted count, the round kind, the verified tokens and the cooking slots.
    """
    kind = drafter["kind"]
    copying = kind in ("copy", "switch")
    threshold = drafter.get("n_min", drafter.get("k"))
    limits = (
        max_new_tokens if isinstance(max_new_tokens, list) else [max_new_tokens] * len(documents)
    )
    eos = set(eos_token_ids)
    queue = deque(enumerate(documents))
    slots = [None] * capacity
    pending = [0] * capacity
    requests = [None] * len(documents)
    rounds = []

    def finish(slot, reason):
        state = slots[slot]
        state.pop("copy", None)
        state["finished_round"] = len(rounds)
        requests[state["request"]] = state | {"termination": reason}
        slots[slot] = None

    def check_done(slot):
        state = slots[slot]
        if state["token_ids"][-1] in eos:
            finish(slot, "eos")
        elif len(state["token_ids"]) >= limits[state["request"]]:
            finish(slot, "length")

    def refill():
        changed = True
        while changed:
            changed = False
            if not static or all(state is None for state in slots):
                for slot in range(capacity):
                    if slots[slot] is None and queue:
                        request, document = queue.popleft()
                        backend.begin(slot, document)
                        slots[slot] = {
                            "request": request,
                            "document": document,
                            "slot": slot,
                            "admitted_round": len(rounds),
                            "cooking": True,
                        }
                        changed = True
            for slot, first in sorted(backend.ready().items()):
                state = slots[slot]
                del state["cooking"]
                state.update(
                    token_ids=[first],
                    live_round=len(rounds),
                    rounds=0,
                    accepted=0,
                    proposed=0,
                    copy_rounds=0,
                    model_rounds=0,
                )
                if copying:
                    state["copy"] = FastCopyState(bases[state["document"]], first)
                pending[slot] = first
                check_done(slot)
                changed = True

    refill()
    while any(state is not None for state in slots):
        cooking = [s for s in range(capacity) if slots[s] is not None and "cooking" in slots[s]]
        live = [s for s in range(capacity) if slots[s] is not None and s not in cooking]
        idle = [s for s in range(capacity) if slots[s] is None]
        remaining = {s: limits[slots[s]["request"]] - len(slots[s]["token_ids"]) for s in live}
        matches = {s: slots[s]["copy"].lookup(threshold) for s in live} if copying else {}
        round_kind = _round_kind(drafter, slots, live, matches)
        before = backend.snapshot()
        inputs = [[token] for token in pending]
        if round_kind == "copy":
            steps, advance = 0, [0] * capacity
            for s in live:
                n, proposal = matches[s]
                if n >= threshold:
                    proposal = proposal[: max(0, min(drafter["width"], remaining[s] - 1))]
                    inputs[s].extend(proposal)
                    advance[s] = len(proposal)
            backend.advance(advance)
            proposed = {s: advance[s] for s in live}
        else:
            gamma = drafter["gamma"] if round_kind == "model" else 0
            steps = min(gamma, max(remaining.values()) - 1) if live else 0
            following = list(pending)
            for _ in range(steps):
                following = backend.draft(following)
                for row, token in zip(inputs, following, strict=True):
                    row.append(token)
            proposed = dict.fromkeys(live, steps)
        target = backend.verify(inputs, idle=idle)
        counts, emitted_counts = [0] * capacity, []
        for slot in live:
            state = slots[slot]
            result = verify_greedy(
                inputs[slot][1:], target[slot], eos_token_ids=eos, max_new_tokens=remaining[slot]
            )
            emitted = result.emitted_tokens
            state["rounds"] += 1
            state["copy_rounds" if round_kind == "copy" else "model_rounds"] += 1
            state["accepted"] += result.accepted_draft_count
            state["proposed"] += proposed[slot]
            state["token_ids"].extend(emitted)
            if copying:
                state["copy"].extend(emitted)
            pending[slot] = emitted[-1]
            counts[slot] = len(emitted)
            emitted_counts.append([slot, state["request"], len(emitted)])
            check_done(slot)
        backend.commit(before, counts)
        rounds.append(
            {
                "steps": steps,
                "emitted": emitted_counts,
                "kind": round_kind,
                "verify_tokens": sum(len(inputs[s]) for s in live),
                "cooking": cooking,
            }
        )
        refill()
    return {"requests": requests, "rounds": rounds, "work": work(requests, rounds, capacity)}


def work(requests, rounds, capacity):
    live_rows = sum(len(r["emitted"]) for r in rounds)
    kinds = [r["kind"] for r in rounds]
    return {
        "rounds": len(rounds),
        "copy_rounds": kinds.count("copy"),
        "model_rounds": kinds.count("model"),
        "cook_rounds": kinds.count("cook"),
        "draft_steps": sum(r["steps"] for r in rounds),
        "verify_columns": sum(r["verify_tokens"] for r in rounds),
        "decode_tokens": sum(len(r["token_ids"]) - 1 for r in requests),
        "live_row_rounds": live_rows,
        "idle_row_rounds": 1 - live_rows / (capacity * len(rounds)) if rounds else 0.0,
        "accepted_drafts": sum(r["accepted"] for r in requests),
        "proposed_drafts": sum(r["proposed"] for r in requests),
        "cooking_row_rounds": sum(len(r["cooking"]) for r in rounds),
    }
