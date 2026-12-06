"""The full-KV baseline under the same serving loop and the same two admission policies.

Each round is one plain decode call over the full cache, one token per request
(``run_stream`` with a model drafter of ``gamma=0``).

- ``FullKVStalling``: ``StallingAdmission`` with MagicDec's decode call.
- ``FullKVFusedAdmission``: prompt chunks ride in the decode call, as for the speculative
  arm. Full KV builds no SnapKV cache, so the last chunk also rides in a round, and the
  request's first token is the prediction at its prompt's last position.

``decode_ragged`` is ``verify_ragged`` for the non-speculative engine: its
``Transformer.forward`` also routes every per-request quantity through pointer arrays.
"""

from __future__ import annotations

import torch

from lckv import lm_head_rows
from lckv.fused_stream import FusedAdmission, StallingAdmission
from lckv.ragged_verify import flat_inputs, plan_ragged, split


def decode_ragged(adapter, rows, *, cooking=()):
    """Run ``rows[r]`` through request ``r`` (``[]`` skips it): one pending token for a
    running request, a prompt chunk for a cooking one. Returns predictions per row."""
    engine, pages = adapter.engine, adapter.pages
    widths, ids, indptr = flat_inputs(engine, rows)
    after = [n + w for n, w in zip(pages.lengths(), widths, strict=True)]
    head, returned = lm_head_rows.ragged_scope(engine, widths, set(cooking))
    with torch.inference_mode():
        pages.set_table(after)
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
            )
        pages.write("cachelens", after)
    return split(predictions.reshape(-1).tolist(), returned)


class FullKVStalling(StallingAdmission):
    def draft(self, pending):
        raise RuntimeError("full-KV decoding drafts nothing; use gamma=0")

    def verify(self, inputs, *, idle=()):
        return [[token] for token in self.adapter.decode([row[0] for row in inputs])]


class FullKVFusedAdmission(FusedAdmission):
    def __init__(self, adapter, prompts, *, chunk):
        super().__init__(adapter, prompts, chunk=chunk)
        self.body = self.prompt_length

    def draft(self, pending):
        raise RuntimeError("full-KV decoding drafts nothing; use gamma=0")

    def _advance(self, slot, last_prediction):
        if self.cooking[slot]["cursor"] == self.prompt_length:
            self.first[slot] = last_prediction
            del self.cooking[slot]

    def forward(self, rows, *, cooking):
        return decode_ragged(self.adapter, rows, cooking=cooking)
