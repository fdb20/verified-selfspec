"""Prefill a new request in chunks while the other requests keep decoding.

A slot whose request is still being prefilled is *cooking*. Its prompt goes in three
parts:

1. ``begin_cooking``: the first chunk, through MagicDec's prefill path for this one row,
   between rounds.
2. Every middle chunk rides in a round's verify call as a cooking row of
   ``lckv.ragged_verify.verify_ragged`` (or in a draft call, ``lckv.draft_cooking``), and
   is committed with the round. ``settle_cooking`` then moves the row's prefix up to its
   new length, so the paged cache treats everything so far as prompt.
3. ``finish_cooking``: the last 32 tokens (the SnapKV observation window) through the
   prefill path with ``is_last``, so MagicDec builds the row's compressed draft cache and
   returns its first output token.

Until step 3 the row's draft cache holds nothing valid; the draft calls of the rounds it
rides in write scratch there that no kept token reads.
"""

from __future__ import annotations

import torch

WINDOW = 32


def _int32(engine, values):
    return torch.tensor(list(values), dtype=torch.int32, device=engine.device)


def _prefill_row(engine, tokens, *, start, first_page, snapkv=False):
    """Run ``tokens`` through MagicDec's prefill for one row whose pages start at
    ``first_page`` and which already holds ``start`` tokens."""
    page, config = engine.page_size, engine.model.config
    total = start + len(tokens)
    count = (total + page - 1) // page
    indices = _int32(engine, range(first_page, first_page + count))
    indptr = _int32(engine, [0, count])
    last = _int32(engine, [(total - 1) % page + 1])
    append = _int32(engine, [0, len(tokens)])
    engine.prefill_wrapper.plan(
        qo_indptr=append,
        paged_kv_indptr=indptr,
        paged_kv_indices=indices,
        paged_kv_last_page_len=last,
        num_qo_heads=config.n_head,
        num_kv_heads=config.n_local_heads,
        head_dim=config.head_dim,
        page_size=page,
        q_data_type=engine.dtype,
        causal=True,
    )
    snapkv_args = ()
    if snapkv:
        draft_pages = engine.draft_budget // page + 1
        snapkv_args = (
            True,
            _int32(engine, [0, draft_pages]),
            _int32(engine, range(draft_pages)),
            _int32(engine, [1]),
        )
    ids = torch.tensor([tokens], dtype=torch.long, device=engine.device)
    predictions = engine.prefill(
        engine.model, ids, _int32(engine, [start]), append, indices, indptr, last, *snapkv_args
    )
    return predictions.reshape(-1).tolist()


def _settle(pages, lengths_by_row):
    lengths = pages.lengths()
    for row, length in lengths_by_row.items():
        lengths[row] = pages.prefix[row] = length
    pages.set_lengths(lengths)


def begin_cooking(adapter, row, tokens):
    """Empty ``row`` and prefill ``tokens`` as its first chunk; returns the predictions."""
    engine = adapter.engine
    with torch.inference_mode():
        stride = engine.max_num_pages_per_request
        predictions = _prefill_row(engine, tokens, start=0, first_page=row * stride)
        _settle(adapter.pages, {row: len(tokens)})
    return predictions


def settle_cooking(adapter, *rows):
    """After a round committed these rows' chunks, make everything so far their prefix."""
    lengths = adapter.pages.lengths()
    with torch.inference_mode():
        _settle(adapter.pages, {row: lengths[row] for row in rows})


def finish_cooking(adapter, row, tokens):
    """Prefill the last ``WINDOW`` tokens with SnapKV; returns the row's first output token.

    SnapKV reads the cache from page zero, which is only right for the first row of a
    call, so for this call each layer's caches are views of this row's pages alone.
    """
    engine, pages = adapter.engine, adapter.pages
    start = pages.lengths()[row]
    stride = engine.max_num_pages_per_request
    draft_pages = engine.draft_budget // engine.page_size + 1
    caches = [layer.attention.kv_cache for layer in engine.model.layers]
    saved = [(cache.kv_cache, cache.draft_cache) for cache in caches]
    with torch.inference_mode():
        try:
            for cache, (target, draft) in zip(caches, saved):
                cache.kv_cache = target[row * stride : (row + 1) * stride]
                first = row * pages.draft_stride
                cache.draft_cache = draft[first : first + draft_pages]
            predictions = _prefill_row(engine, tokens, start=start, first_page=0, snapkv=True)
        finally:
            for cache, (target, draft) in zip(caches, saved):
                cache.kv_cache, cache.draft_cache = target, draft
        _settle(pages, {row: start + len(tokens)})
    return predictions[-1]
