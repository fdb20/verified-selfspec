"""Speculative decoding emits exactly the full-KV tokens (MagicDec on CPU)."""

import magicdec_cpu
import pytest

from lckv.decoding import decode_full, decode_speculative
from lckv.magicdec_adapter import MagicDecAdapter
from lckv.snapkv_mask import fix_snapkv_mask
from lckv.verification import verify_greedy


def test_verify_greedy_keeps_matching_prefix_plus_one_target_token():
    assert verify_greedy([5, 6, 7], [5, 6, 9, 4]).emitted_tokens == (5, 6, 9)
    assert verify_greedy([5, 6], [5, 6, 3]).emitted_tokens == (5, 6, 3)
    assert verify_greedy([5, 6], [5, 6, 3]).accepted_draft_count == 2
    assert verify_greedy([5, 6, 7], [5, 6, 7, 8], eos_token_ids=[6]).emitted_tokens == (5, 6)
    assert verify_greedy([5, 6, 7], [5, 6, 7, 8], max_new_tokens=2).emitted_tokens == (5, 6)


def full_kv(prompts, limits, eos, capacity):
    engine = magicdec_cpu.make_engine(spec=False, batch=len(prompts), capacity=capacity)
    return decode_full(MagicDecAdapter(engine), prompts, max_new_tokens=limits, eos_token_ids=eos)


@pytest.mark.parametrize(
    "batch, length, budget, capacity, limits, eos",
    [
        (2, 288, 129, 512, 60, ()),
        (3, 288, 129, 512, [40, 70, 25], ()),
        (2, 416, 257, 768, 90, (5, 17)),
        (4, 160, 129, 512, [100, 30, 60, 80], (3,)),
    ],
)
@pytest.mark.parametrize("verifier", ["fast", "exact"])
def test_speculation_emits_the_full_kv_tokens(
    batch, length, budget, capacity, limits, eos, verifier
):
    prompts = magicdec_cpu.prompts(batch=batch, length=length)
    expected = full_kv(prompts, limits, eos, capacity)
    for gamma in (1, 3, 7):
        engine = magicdec_cpu.make_engine(batch=batch, capacity=capacity, budget=budget)
        result = decode_speculative(
            MagicDecAdapter(engine, verifier=verifier),
            prompts,
            gamma=gamma,
            max_new_tokens=limits,
            eos_token_ids=eos,
        )
        assert result["token_ids"] == expected["token_ids"]
        assert result["termination"] == expected["termination"]
        rejected = sum(
            width * len(accepted) - sum(accepted) for width, _, accepted in result["rounds"]
        )
        assert gamma == 1 or rejected > 0  # the rollback path is exercised


def test_corrected_snapkv_mask_keeps_outputs():
    prompts = magicdec_cpu.prompts(batch=2, length=288, seed=3)
    expected = full_kv(prompts, 50, (), 512)
    engine = magicdec_cpu.make_engine(batch=2, capacity=512)
    fix_snapkv_mask(engine)
    result = decode_speculative(MagicDecAdapter(engine), prompts, gamma=3, max_new_tokens=50)
    assert result["token_ids"] == expected["token_ids"]
