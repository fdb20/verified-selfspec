"""Compute the output projection only at the positions whose prediction is read.

MagicDec ends every prefill, decode and verify call with ``output(norm(x))`` over all of
the call's tokens. For a prompt chunk only the last position's prediction is used, and
the head is 545M of Qwen2.5-7B's 7.6B parameters, so the rest is wasted work (and, for
1,024-token chunks at batch 12, 3.5 GiB of logits).

``install(engine)`` adds a forward pre-hook on the final norm that keeps only the selected
positions while a selection is active, and wraps ``engine.prefill`` so every prefill call
keeps each row's last position. Ragged calls select their own positions with
``ragged_scope``. Draft, decode and verify calls without prompt chunks select nothing and
run unchanged. The norm works per position, so selecting before it is exact.
"""

from __future__ import annotations

import contextlib

import torch

LAST = "last"


class LMHeadRows:
    def __init__(self, engine):
        self.engine = engine
        self.selection = None
        self.kept = self.skipped = 0
        self._prefill = engine.prefill
        # Hooked before the final norm rather than the head because MagicDec's
        # tensor-parallel argmax sizes its buffers from the norm's output.
        self._handle = engine.model.norm.register_forward_pre_hook(self._narrow)

        def prefill(*args, **kwargs):
            with self.selecting(LAST):
                return self._prefill(*args, **kwargs)

        engine.prefill = prefill

    def _narrow(self, _module, args):
        if self.selection is None:
            return None
        (x,) = args
        if isinstance(self.selection, str):
            narrowed = x[:, -1:].contiguous()
        else:
            narrowed = x.index_select(1, self.selection)
        self.kept += narrowed.shape[0] * narrowed.shape[1]
        self.skipped += (x.shape[1] - narrowed.shape[1]) * x.shape[0]
        return (narrowed,)

    @contextlib.contextmanager
    def selecting(self, selection):
        """Keep ``LAST`` or the given positions (a LongTensor along dim 1) inside the block."""
        self.selection = selection
        try:
            yield
        finally:
            self.selection = None

    def close(self):
        self._handle.remove()
        self.engine.prefill = self._prefill
        del vars(self.engine)["lm_head_rows"]


def install(engine):
    handle = LMHeadRows(engine)
    vars(engine)["lm_head_rows"] = handle
    return handle


def active(engine):
    return vars(engine).get("lm_head_rows")


def ragged_scope(engine, widths, cooking):
    """The head selection for a ragged call, and how many predictions each row gets back.

    With the mode installed a cooking row (a prompt chunk) returns only its last
    prediction; every other row returns one per token.
    """
    head = active(engine)
    if head is None or not cooking:
        return contextlib.nullcontext(), list(widths)
    keep, returned, start = [], [], 0
    for row, width in enumerate(widths):
        if row in cooking:
            keep.append(start + width - 1)
            returned.append(1)
        else:
            keep.extend(range(start, start + width))
            returned.append(width)
        start += width
    index = torch.tensor(keep, dtype=torch.long, device=engine.device)
    return head.selecting(index), returned
