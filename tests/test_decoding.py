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


def test_corrected_snapkv_mask_keeps_outputs():
    prompts = magicdec_cpu.prompts(batch=2, length=288, seed=3)
    expected = full_kv(prompts, 50, (), 512)
    engine = magicdec_cpu.make_engine(batch=2, capacity=512)
    fix_snapkv_mask(engine)
    result = decode_speculative(MagicDecAdapter(engine), prompts, gamma=3, max_new_tokens=50)
    assert result["token_ids"] == expected["token_ids"]


@pytest.mark.parametrize("verifier", ["fast", "exact"])
@pytest.mark.parametrize("stable_draft", [False, True])
def test_one_engine_serves_repeated_prefills(verifier, stable_draft):
    """The decode benchmark prefills one engine again for every sample and draft length."""
    prompt_sets = [magicdec_cpu.prompts(batch=3, length=288, seed=seed) for seed in (40, 41)]
    expected = [full_kv(prompts, [30, 45, 20], (), 512)["token_ids"] for prompts in prompt_sets]
    engine = magicdec_cpu.make_engine(batch=3, capacity=512)
    adapter = MagicDecAdapter(engine, verifier=verifier, stable_draft=stable_draft)
    draft_caches = None
    for index, gamma in enumerate([3, 7, 7, 3, 1]):
        result = decode_speculative(
            adapter, prompt_sets[index % 2], gamma=gamma, max_new_tokens=[30, 45, 20]
        )
        assert result["token_ids"] == expected[index % 2]
        caches = [layer.attention.kv_cache.draft_cache for layer in engine.model.layers]
        if stable_draft and draft_caches is not None:
            assert all(a is b for a, b in zip(caches, draft_caches))
        draft_caches = caches


@pytest.mark.parametrize("length, budget", [(256, 129), (288, 130), (160, 257)])
def test_prefill_rejects_lengths_snapkv_cannot_use(length, budget):
    engine = magicdec_cpu.make_engine(batch=2, capacity=512, budget=budget)
    with pytest.raises(ValueError, match="128 k"):
        MagicDecAdapter(engine).prefill(magicdec_cpu.prompts(batch=2, length=length))


def true_rejections(result, limits):
    """Rounds in which a running request rejected a draft (not just hit its output limit)."""
    emitted, count = [1] * len(limits), 0
    for width, counts, accepted in result["rounds"]:
        for row, (n, kept) in enumerate(zip(counts, accepted)):
            if n and kept < width and emitted[row] + n < limits[row]:
                count += 1
            emitted[row] += n
    return count


@pytest.mark.parametrize("verifier", ["fast", "exact"])
def test_rejected_drafts_are_rolled_back(verifier):
    prompts = magicdec_cpu.prompts(batch=4, length=416)
    expected = full_kv(prompts, 150, (), 768)
    for gamma in (3, 7):
        engine = magicdec_cpu.make_engine(batch=4, capacity=768)
        result = decode_speculative(
            MagicDecAdapter(engine, verifier=verifier), prompts, gamma=gamma, max_new_tokens=150
        )
        assert result["token_ids"] == expected["token_ids"]
        assert true_rejections(result, [150] * 4) >= 100
