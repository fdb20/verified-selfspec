"""Verification one layer at a time against a GPU staging slot.

For each layer of a verify call the controller zeroes a GPU slot of the layer's full
cache shape, copies the layer's committed pages into it from the host store, runs the
layer, waits for the device, and copies back the pages the round appended to (into the
store's journal). The next layer reuses the slot. ``lckv.offload_prefetch`` overlaps
the next layer's copy with this layer's compute.
"""

from __future__ import annotations

import time
from collections import defaultdict

import torch


class OffloadController:
    slots_used = 1

    def __init__(self, store, device):
        self.store, self.device = store, torch.device(device)
        self.slots = [
            torch.empty(store.shape, dtype=store.dtype, device=self.device)
            for _ in range(self.slots_used)
        ]
        self.seconds = defaultdict(float)

    def sync(self):
        # Native attention may use internal streams, so wait for the whole device.
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def _timed(self, phase, function, *args):
        started = time.perf_counter()
        result = function(*args)
        self.sync()
        self.seconds[phase] += time.perf_counter() - started
        return result

    def load(self, slot, layer):
        with torch.inference_mode():
            slot.zero_()
            for page, source in self.store.occupied(layer):
                slot[page : page + source.shape[0]].copy_(source, non_blocking=True)

    def save(self, slot, spans):
        with torch.inference_mode():
            for page, destination in spans:
                destination.copy_(slot[page : page + destination.shape[0]], non_blocking=True)

    def initialize(self, targets, lengths):
        """Copy a native prefill's GPU target caches to the host."""
        self.sync()
        for layer, target in enumerate(targets):
            self.save(target, self.store.occupied(layer, lengths))
        self.sync()
        self.store.lengths = list(lengths)

    def initialize_streamed(self, lengths, compute_layer):
        """Streamed prefill: each layer computes into the slot, then goes to the host."""
        slot = self.slots[0]
        for layer in range(self.store.num_layers):
            with torch.inference_mode():
                slot.zero_()
            self._timed("prefill_compute", compute_layer, layer, slot)
            self._timed("initial_d2h", self.save, slot, self.store.occupied(layer, lengths))
        self.store.lengths = list(lengths)

    def begin_round(self, width):
        if width > self.store.max_width:
            raise ValueError(
                f"the host journal holds rounds of at most {self.store.max_width} tokens"
            )
        self.store.round_width = width

    def run_layer(self, layer, compute):
        slot = self.slots[0]
        self._timed("reload_h2d", self.load, slot, layer)
        result = self._timed("compute", compute, slot)
        self._timed("journal_d2h", self.save, slot, self.store.dirty(layer))
        return result

    def commit(self, counts):
        started = time.perf_counter()
        self.store.commit(counts)
        self.seconds["host_commit"] += time.perf_counter() - started
