"""Prefill chunks of a new prompt inside the draft calls too, not only the verify call.

With fused admission alone a cooking request gets one chunk per round, in the verify
call, and waits through the round's gamma draft calls. A draft call reads every weight to
produce one token per request, the same idle compute a verify call has, so here each draft
call also carries a chunk for every cooking request:

- running requests draft as in MagicDec's draft call: K/V appended to the draft cache,
  attention over the draft cache;
- a cooking request's chunk follows the verify path: K/V appended to its target pages,
  attention over its target pages, planned ragged with zero width for the other requests;
- both share each layer's projections and MLP: one ``wqkv``, ``wo`` and MLP call per
  layer over all tokens. The output head runs on the draft tokens only.

MagicDec's ``Attention.draft_forward`` sends every request to the draft cache, so the
layer loop is written out here following its source. After the call a cooking request is
settled at its new length (prefix, target and draft lengths equal), so the round's later
calls see it as a request with an empty draft scratch.
"""

from __future__ import annotations

import time
from itertools import accumulate

import torch

from lckv.hybrid_fused import CopyFusedAdmission
from lckv.ragged_verify import plan_ragged


def _forward(engine, ids, draft_indptr, draft_pos, chunk_indptr, target_pos):
    """The draft tokens ``ids[:, :B]`` through the draft path and the chunks after them
    through the target path, in one pass over the layers; returns the drafts' argmax."""
    model, batch = engine.model, engine.batch_size
    total = ids.shape[1]
    x = model.tok_embeddings(ids)
    for layer in model.layers:
        attention = layer.attention
        kv_size = attention.n_local_heads * attention.head_dim
        q, k, v = attention.wqkv(layer.attention_norm(x)).split(
            [attention.dim, kv_size, kv_size], dim=-1
        )
        q = q.view(total, attention.n_head, attention.head_dim)
        k = k.view(total, attention.n_local_heads, attention.head_dim)
        v = v.contiguous().view(total, attention.n_local_heads, attention.head_dim)
        draft_q, draft_k = attention.rope(q[:batch], k[:batch], draft_indptr, draft_pos)
        chunk_q, chunk_k = attention.rope(q[batch:], k[batch:], chunk_indptr, target_pos)
        draft_cache = attention.kv_cache.update_draft(
            draft_k,
            v[:batch],
            draft_indptr,
            engine.draft_paged_kv_indices,
            engine.draft_paged_kv_indptr,
            engine.draft_paged_kv_last_page_len,
        )
        target_cache = attention.kv_cache.update_target(
            chunk_k,
            v[batch:],
            chunk_indptr,
            engine.paged_kv_indices,
            engine.paged_kv_indptr,
            engine.paged_kv_last_page_len,
        )
        y = torch.cat(
            [
                attention.attn_draft(draft_q, draft_cache),
                attention.attn_decode(chunk_q, target_cache),
            ]
        )
        h = x + attention.wo(y.contiguous().view(1, total, attention.dim))
        x = h + layer.feed_forward(layer.ffn_norm(h))
    return torch.argmax(model.output(model.norm(x[:, :batch])), dim=-1)


def draft_cooking(adapter, pending, chunks):
    """One draft step for every request, with ``chunks[row]`` prompt tokens prefilled beside
    it. Returns one drafted token per request; a cooking request's draft is discarded."""
    engine, pages = adapter.engine, adapter.pages
    batch = engine.batch_size
    widths = [len(chunks.get(row, ())) for row in range(batch)]
    target_after = [n + w for n, w in zip(pages.lengths(), widths, strict=True)]
    draft_after = [n + 1 for n in pages.lengths(draft=True)]
    settled = list(draft_after)
    for row in chunks:
        settled[row] = target_after[row]
    flat = list(pending) + [token for row in sorted(chunks) for token in chunks[row]]
    ids = torch.tensor([flat], dtype=torch.long, device=engine.device)
    chunk_indptr = torch.tensor([0, *accumulate(widths)], dtype=torch.int32, device=engine.device)
    with torch.inference_mode():
        # Positions are read before either length advances.
        draft_pos, target_pos = engine.draft_cachelens.clone(), engine.cachelens.clone()
        draft_indptr = engine.qo_indptr * 1
        pages.set_table(pages.physical(draft_after, draft=True), draft=True)
        pages.plan(engine.draft_wrapper, draft_indptr, draft=True)
        pages.set_table(target_after)
        plan_ragged(engine, chunk_indptr)
        predictions = _forward(engine, ids, draft_indptr, draft_pos, chunk_indptr, target_pos)
        pages.write("cachelens", target_after)
        for row in chunks:
            pages.prefix[row] = target_after[row]
        pages.write("draft_cachelens", settled)
        pages.set_table(pages.physical(settled, draft=True), draft=True)
    return predictions.reshape(-1).tolist()


class DraftCookingAdmission(CopyFusedAdmission):
    """Fused admission whose draft calls carry a chunk for every cooking request too.

    ``chunk`` is the verify call's chunk, ``draft_chunk`` the draft calls' (default: the
    same). The host time of draft calls with and without a chunk is kept in ``calls``.
    """

    def __init__(self, adapter, prompts, *, chunk, draft_chunk=None):
        super().__init__(adapter, prompts, chunk=chunk)
        self.draft_chunk = chunk if draft_chunk is None else draft_chunk
        self.cooked_this_round = {}
        self.calls.update(
            draft_chunks=0,
            fused_draft_calls=0,
            native_draft_calls=0,
            fused_draft_seconds=0.0,
            native_draft_seconds=0.0,
        )

    def cooked(self, slot):
        return self.cooked_this_round.get(slot, 0)

    def end_round(self):
        self.cooked_this_round = {}

    def draft(self, pending):
        chunks = {}
        for slot in self.cooking:
            tokens = self.next_chunk(slot, self.draft_chunk, self.cooked(slot))
            if tokens:
                chunks[slot] = tokens
        started = time.perf_counter()
        if not chunks:
            drafted = self.adapter.draft(pending)
            self.calls["native_draft_calls"] += 1
            self.calls["native_draft_seconds"] += time.perf_counter() - started
            return drafted
        drafted = draft_cooking(self.adapter, list(pending), chunks)
        self.calls["fused_draft_calls"] += 1
        self.calls["fused_draft_seconds"] += time.perf_counter() - started
        self.calls["draft_chunks"] += len(chunks)
        for slot, tokens in chunks.items():
            self.cooked_this_round[slot] = self.cooked(slot) + len(tokens)
        return drafted
