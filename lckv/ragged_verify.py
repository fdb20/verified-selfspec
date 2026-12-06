"""One verify call in which each request has its own number of query positions.

MagicDec plans verification with ``qo_indptr = arange(B + 1) * width``: every request
verifies the same number of tokens. The FlashInfer kernel underneath accepts any
``qo_indptr``, and ``Transformer.verify`` routes every per-request quantity (RoPE
offsets, KV appends, attention) through pointer arrays, so it also runs the tokens of
all requests as one ``(1, N)`` row with ragged pointers, unchanged.

A request with zero positions is skipped by every kernel. A *cooking* request carries a
chunk of a new prompt instead of drafted tokens (``lckv.fused_admission``): its K/V is
appended to its target pages like any verified token.
"""

from __future__ import annotations

from itertools import accumulate

import torch

from lckv import lm_head_rows


def split(flat, widths):
    rows, start = [], 0
    for width in widths:
        rows.append(flat[start : start + width])
        start += width
    return rows


def plan_ragged(engine, indptr):
    """Plan the decode wrapper for per-request query counts ``indptr``."""
    config = engine.model.config
    engine.decode_wrapper.plan(
        qo_indptr=indptr,
        paged_kv_indptr=engine.paged_kv_indptr,
        paged_kv_indices=engine.paged_kv_indices,
        paged_kv_last_page_len=engine.paged_kv_last_page_len,
        num_qo_heads=config.n_head,
        num_kv_heads=config.n_local_heads,
        head_dim=config.head_dim,
        page_size=engine.page_size,
        q_data_type=engine.dtype,
        causal=True,
    )


def flat_inputs(engine, rows):
    widths = [len(row) for row in rows]
    ids = torch.tensor([[t for row in rows for t in row]], dtype=torch.long, device=engine.device)
    indptr = torch.tensor([0, *accumulate(widths)], dtype=torch.int32, device=engine.device)
    return widths, ids, indptr


def verify_ragged(adapter, rows, *, cooking=()):
    """Verify ``rows[r]`` in request ``r`` (``[]`` skips it); returns predictions per row.

    A live request must have drafted ``len(rows[r]) - 1`` tokens, as for MagicDec's verify.
    A skipped request loses its drafts.
    """
    engine, pages = adapter.engine, adapter.pages
    widths, ids, indptr = flat_inputs(engine, rows)
    after = [n + w for n, w in zip(pages.lengths(), widths, strict=True)]
    head, returned = lm_head_rows.ragged_scope(engine, widths, set(cooking))
    with torch.inference_mode():
        # What pre_verify does, per request. Verification appends each token's target
        # K/V to the draft cache too, so both caches end at ``after``.
        pages.set_table(after)
        pages.write("draft_cachelens", after)
        pages.set_table(pages.physical(after, draft=True), draft=True)
        plan_ragged(engine, indptr)
        with head:
            predictions = engine.model_forward(
                engine.model,
                ids,
                engine.cachelens,
                indptr,
                engine.paged_kv_indices,
                engine.paged_kv_indptr,
                engine.paged_kv_last_page_len,
                engine.draft_paged_kv_indices,
                engine.draft_paged_kv_indptr,
                engine.draft_paged_kv_last_page_len,
            )
        pages.write("cachelens", after)
    return split(predictions.reshape(-1).tolist(), returned)
