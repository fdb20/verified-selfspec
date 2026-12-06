"""Self-speculation with the full target cache in CPU memory, as VeriCache proposes.

``OffloadAdapter`` wraps a ``MagicDecAdapter`` and keeps its interface. Drafting reads
only the compressed draft cache, which stays on the GPU. During verification each
layer's ``verify`` runs inside the controller (``lckv.offload_staging``), which brings
that layer's committed KV into a GPU staging slot and saves the round's appended pages
to the host. ``commit`` keeps the accepted tokens on the host and on the GPU tables.

Prefill is either MagicDec's own, after which the GPU target caches are copied to the
host and freed, or streamed (``lckv.streamed_prefill``), which never allocates them.
"""

from __future__ import annotations

from contextlib import contextmanager

import torch

from lckv.offload_prefetch import PrefetchController
from lckv.offload_staging import OffloadController
from lckv.offload_store import HostKVStore
from lckv.streamed_prefill import streamed_encode


class OffloadAdapter:
    def __init__(self, adapter, *, prefetch=False, streamed=False, max_width=16):
        self.inner, self.engine = adapter, adapter.engine
        self.streamed, self.max_width = streamed, max_width
        self.controller_type = PrefetchController if prefetch else OffloadController
        self.controller = None
        caches = [layer.attention.kv_cache for layer in self.engine.model.layers]
        if streamed:
            geometry = self.engine.streamed_geometry
            self.shape, self.dtype = geometry.shape, geometry.dtype
        else:
            self.shape, self.dtype = tuple(caches[0].kv_cache.shape), caches[0].kv_cache.dtype

    @property
    def pages(self):
        return self.inner.pages

    def _caches(self):
        return [layer.attention.kv_cache for layer in self.engine.model.layers]

    def _new_controller(self):
        engine = self.engine
        self.controller = None  # free the old staging slots and host store first
        store = HostKVStore(
            layers=len(engine.model.layers),
            batch=engine.batch_size,
            row_stride=engine.max_num_pages_per_request,
            kv_heads=self.shape[3],
            head_dim=self.shape[4],
            dtype=self.dtype,
            page_size=engine.page_size,
            max_width=self.max_width,
            pin_memory=torch.device(engine.device).type == "cuda",
        )
        self.controller = self.controller_type(store, engine.device)

    def prefill(self, prompts):
        engine, pages = self.engine, self.inner.pages
        if self.streamed:
            self._new_controller()
            lengths = [len(p) for p in prompts]

            def encode(input_ids, benchmark=False):
                pages.prepare_streamed_draft(lengths)
                stride = pages.draft_stride if pages.draft_allocation == "direct" else None
                return streamed_encode(engine, input_ids, self.controller, draft_stride=stride)

            native = vars(engine).get("encode")
            engine.encode = encode
            try:
                return self.inner.prefill(prompts)
            finally:
                if native is None:
                    del engine.encode
                else:
                    engine.encode = native
        if self._caches()[0].kv_cache is None:  # freed after the previous prefill
            self.controller = None  # free the staging slots first
            with torch.inference_mode():
                for cache in self._caches():
                    cache.kv_cache = torch.zeros(self.shape, dtype=self.dtype, device=engine.device)
        first = self.inner.prefill(prompts)
        self._new_controller()
        self.controller.initialize([c.kv_cache for c in self._caches()], pages.lengths())
        for cache in self._caches():
            cache.kv_cache = None
        return first

    def snapshot(self):
        return self.inner.snapshot()

    def draft(self, pending):
        return self.inner.draft(pending)

    @contextmanager
    def _staged_layers(self):
        layers = self.engine.model.layers
        for index, layer in enumerate(layers):
            native, cache = layer.verify, layer.attention.kv_cache

            def verify(*args, _index=index, _native=native, _cache=cache, **kwargs):
                def compute(slot):
                    _cache.kv_cache = slot
                    try:
                        return _native(*args, **kwargs)
                    finally:
                        _cache.kv_cache = None

                return self.controller.run_layer(_index, compute)

            layer.verify = verify
        try:
            yield
        finally:
            for layer in layers:
                del layer.verify

    def verify(self, inputs):
        self.controller.begin_round(len(inputs[0]))
        with self._staged_layers():
            return self.inner.verify(inputs)

    def commit(self, before, counts):
        self.controller.commit(counts)
        self.inner.commit(before, counts)
