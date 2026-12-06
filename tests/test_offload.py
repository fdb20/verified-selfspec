"""With the full cache in CPU memory, decoding is byte-for-byte the GPU-resident run."""

import magicdec_cpu
import pytest
import torch

from lckv.decoding import decode_speculative
from lckv.magicdec_adapter import MagicDecAdapter
from lckv.offload_adapter import OffloadAdapter
from lckv.single_prefill import install_single_prefill


def committed(cache, row, stride, length):
    """A row's first ``length`` tokens of K and V from a paged cache."""
    block = cache[row * stride : (row + 1) * stride]
    return block.permute(1, 0, 2, 3, 4).reshape(2, -1, *cache.shape[3:])[:, :length]


@pytest.mark.parametrize(
    "prefix, batch, verifier, streamed, prefetch",
    [
        (288, 2, "fast", None, False),
        (288, 2, "exact", None, True),
        (160, 2, "fast", "late", False),
        (416, 3, "exact", "early", True),
        (288, 4, "fast", "direct", True),
    ],
)
def test_offloaded_decoding_matches_resident(prefix, batch, verifier, streamed, prefetch):
    capacity = -(-(prefix + 224) // 128) * 128
    budget = 129 if prefix < 400 else 257
    prompts = magicdec_cpu.prompts(batch, prefix, seed=prefix + batch)
    limits = [40, 25, 33, 18][:batch]
    resident = MagicDecAdapter(
        magicdec_cpu.make_engine(batch=batch, capacity=capacity, budget=budget), verifier=verifier
    )
    expected = decode_speculative(resident, prompts, gamma=7, max_new_tokens=limits)
    engine = magicdec_cpu.make_engine(
        batch=batch, capacity=capacity, budget=budget, streamed=streamed
    )
    offloaded = OffloadAdapter(
        MagicDecAdapter(engine, verifier=verifier), prefetch=prefetch, streamed=streamed is not None
    )
    result = decode_speculative(offloaded, prompts, gamma=7, max_new_tokens=limits)
    assert result == expected
    store = offloaded.controller.store
    stride = engine.max_num_pages_per_request
    assert store.lengths == resident.pages.lengths()
    for layer, host in zip(resident.engine.model.layers, store.backing):
        for row, length in enumerate(store.lengths):
            assert torch.equal(
                committed(host, row, stride, length),
                committed(layer.attention.kv_cache.kv_cache, row, stride, length),
            )
    assert all(layer.attention.kv_cache.kv_cache is None for layer in engine.model.layers)


def test_single_prefill_matches_batched_prefill():
    prompts = magicdec_cpu.prompts(3, 416, seed=9)
    batched = MagicDecAdapter(magicdec_cpu.make_engine(batch=3, capacity=640, budget=257))
    expected = decode_speculative(batched, prompts, gamma=3, max_new_tokens=30)
    engine = magicdec_cpu.make_engine(batch=3, capacity=640, budget=257)
    install_single_prefill(engine)
    result = decode_speculative(MagicDecAdapter(engine), prompts, gamma=3, max_new_tokens=30)
    assert result == expected
