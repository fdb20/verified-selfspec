"""The full target KV cache in CPU memory, laid out like MagicDec's GPU cache.

Following VeriCache, the full cache lives in pinned host memory and only the compressed
draft cache stays on the GPU. Each layer's host tensor has MagicDec's shape
``(batch * row_stride, 2, 128, kv_heads, head_dim)``, so a row's pages copy to and
from a GPU staging slot without any reindexing.

Committed tokens live in ``backing``. A verify round appends up to ``max_width`` tokens
per request that may still be rejected, so the pages it touches go to a small per-layer
``journal`` first; ``commit`` copies only the accepted tokens into ``backing``.
"""

from __future__ import annotations

import torch


class HostKVStore:
    def __init__(
        self,
        *,
        layers,
        batch,
        row_stride,
        kv_heads,
        head_dim,
        dtype=torch.bfloat16,
        page_size=128,
        max_width=16,
        pin_memory=True,
    ):
        self.batch, self.row_stride, self.page_size = batch, row_stride, page_size
        self.shape = (batch * row_stride, 2, page_size, kv_heads, head_dim)
        self.dtype, self.max_width = dtype, max_width
        # Pages a round of up to ``max_width`` tokens can touch, starting anywhere in a page.
        self.journal_pages = (page_size - 1 + max_width + page_size - 1) // page_size
        journal_shape = (batch * self.journal_pages, *self.shape[1:])
        self.backing = [
            torch.zeros(self.shape, dtype=dtype, pin_memory=pin_memory) for _ in range(layers)
        ]
        self.journal = [
            torch.zeros(journal_shape, dtype=dtype, pin_memory=pin_memory) for _ in range(layers)
        ]
        self.lengths = None
        self.round_width = None

    @property
    def num_layers(self):
        return len(self.backing)

    @property
    def nbytes(self):
        return sum(t.numel() * t.element_size() for t in (*self.backing, *self.journal))

    def occupied(self, layer, lengths=None):
        """``(first page, host pages)`` for each request's committed tokens."""
        spans = []
        for row, length in enumerate(self.lengths if lengths is None else lengths):
            pages = (length + self.page_size - 1) // self.page_size
            if pages:
                start = row * self.row_stride
                spans.append((start, self.backing[layer][start : start + pages]))
        return spans

    def dirty(self, layer):
        """``(first page, journal pages)`` for the pages this round's appends touch."""
        spans = []
        for row, length in enumerate(self.lengths):
            first = length // self.page_size
            last = (length + self.round_width - 1) // self.page_size
            start = row * self.journal_pages
            spans.append(
                (
                    row * self.row_stride + first,
                    self.journal[layer][start : start + last - first + 1],
                )
            )
        return spans

    def commit(self, counts):
        """Copy each request's first ``counts[r]`` appended tokens into ``backing``."""
        with torch.inference_mode():
            for backing, journal in zip(self.backing, self.journal):
                for row, (length, count) in enumerate(zip(self.lengths, counts)):
                    first_dirty = length // self.page_size
                    position, end = length, length + count
                    while position < end:
                        page, offset = divmod(position, self.page_size)
                        width = min(self.page_size - offset, end - position)
                        source = journal[row * self.journal_pages + page - first_dirty]
                        backing[row * self.row_stride + page, :, offset : offset + width].copy_(
                            source[:, offset : offset + width]
                        )
                        position += width
        self.lengths = [n + c for n, c in zip(self.lengths, counts)]
        self.round_width = None
