"""Two staging slots: the next layer's host-to-GPU copy overlaps this layer's compute.

Layer ``L`` computes in slot ``L % 2`` while the copy for layer ``L + 1`` runs into the
other slot on a separate CUDA stream. The device-wide wait after the compute also covers
that copy, so the next layer starts with its slot ready. The appended pages still go back
to the host before the slot is reused, two layers later.
"""

from __future__ import annotations

import time

import torch

from lckv.offload_staging import OffloadController


class PrefetchController(OffloadController):
    slots_used = 2

    def __init__(self, store, device):
        super().__init__(store, device)
        cuda = self.device.type == "cuda"
        self.stream = torch.cuda.Stream(device=self.device) if cuda else None
        self.ready = torch.cuda.Event() if cuda else None

    def enqueue(self, layer):
        slot = self.slots[layer % 2]
        if self.stream is None:
            self.load(slot, layer)
            return
        self.stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(self.stream):
            self.load(slot, layer)
            self.ready.record(self.stream)

    def run_layer(self, layer, compute):
        slot = self.slots[layer % 2]
        if layer == 0:
            started = time.perf_counter()
            self.enqueue(0)
            if self.ready is not None:
                self.ready.synchronize()
            self.seconds["first_load"] += time.perf_counter() - started
        if layer + 1 < self.store.num_layers:
            self.enqueue(layer + 1)
        result = self._timed("compute", compute, slot)
        self._timed("journal_d2h", self.save, slot, self.store.dirty(layer))
        return result
