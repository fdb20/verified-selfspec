"""Every admission policy and drafter serves the full-KV tokens (MagicDec on CPU)."""

import magicdec_cpu
import pytest
import torch

from lckv import lm_head_rows
from lckv.draft_cooking import DraftCookingAdmission
from lckv.full_kv_fused import FullKVFusedAdmission, FullKVStalling
from lckv.fused_stream import FusedAdmission, StallingAdmission, init_slots
from lckv.hybrid_fused import DRAFTERS, FastCopyState, PromptBase, prompt_bases
from lckv.magicdec_adapter import MagicDecAdapter
from lckv.stage3_stream import run_stream

BATCH = 3
STREAM = ["a", "b", "c", "d", "e", "a", "c", "b", "d"]
LIMITS = [5, 17, 40, 1, 23, 9, 31, 12, 7]
DRAFTERS = {**DRAFTERS, "model_g0": {"kind": "model", "gamma": 0}}


def prompts(prefix):
    """Prompts that repeat a short block, so that copy lookups find matches."""
    result = {}
    for index, name in enumerate("abcde"):
        row = magicdec_cpu.prompts(batch=1, length=prefix, seed=31 + index)[0]
        block = row[: 40 + 7 * index]
        result[name] = (block * (prefix // len(block) + 1))[: prefix - 64] + row[-64:]
    return result


def serve(prefix, backend_type, drafter, *, lm_head=False, static=False, **options):
    speculative = backend_type not in (FullKVStalling, FullKVFusedAdmission)
    engine = magicdec_cpu.make_engine(spec=speculative, batch=BATCH, capacity=prefix + 480)
    if lm_head:
        lm_head_rows.install(engine)
    adapter = MagicDecAdapter(engine)
    init_slots(adapter, prefix)
    backend = backend_type(adapter, prompts(prefix), **options)
    return run_stream(
        backend,
        STREAM,
        capacity=BATCH,
        drafter=DRAFTERS[drafter],
        max_new_tokens=LIMITS,
        bases=prompt_bases(prompts(prefix)),
        static=static,
    )


def outputs(result):
    return [request["token_ids"] for request in result["requests"]]


@pytest.mark.parametrize("prefix", [544, 1568])  # the prompt body ends in one round, or several
def test_every_arm_serves_the_full_kv_tokens(prefix):
    expected = outputs(serve(prefix, FullKVStalling, "model_g0"))
    assert [len(tokens) for tokens in expected] == LIMITS
    arms = [
        (FullKVFusedAdmission, "model_g0", {"chunk": 128}),
        (StallingAdmission, "model_g3", {}),
        (FusedAdmission, "model_g1", {"chunk": 128}),
        (FusedAdmission, "model_g3", {"chunk": 256}),
        (FusedAdmission, "copy_w15", {"chunk": 128}),
        (FusedAdmission, "hybrid_switch", {"chunk": 128}),
        (DraftCookingAdmission, "model_g3", {"chunk": 128, "draft_chunk": 128}),
        (DraftCookingAdmission, "hybrid_switch", {"chunk": 256, "draft_chunk": 128}),
    ]
    for backend_type, drafter, options in arms:
        for lm_head in (False, True):
            result = serve(prefix, backend_type, drafter, lm_head=lm_head, **options)
            assert outputs(result) == expected, (backend_type.__name__, drafter, lm_head)


def test_static_batching_serves_the_same_tokens_in_more_rounds():
    continuous = serve(544, StallingAdmission, "model_g3")
    static = serve(544, StallingAdmission, "model_g3", static=True)
    assert outputs(static) == outputs(continuous)
    assert static["work"]["rounds"] > continuous["work"]["rounds"]


def test_draft_call_cooking_admits_requests_in_fewer_rounds():
    def waiting(result):
        return sum(r["live_round"] - r["admitted_round"] for r in result["requests"])

    fused = serve(1568, FusedAdmission, "model_g3", chunk=128)
    cooked = serve(1568, DraftCookingAdmission, "model_g3", chunk=128)
    assert waiting(cooked) < waiting(fused)


def lookup_reference(seq, n_min, n_max=8, cap=16):
    """The copy lookup by direct search: the index must give the same answers."""
    end = len(seq)
    for n in range(min(n_max, end - 1), n_min - 1, -1):
        key = seq[end - n :]
        for start in range(end - n - 1, -1, -1):
            if seq[start : start + n] == key:
                return n, list(seq[start + n : min(end, start + n + cap)])
    return 0, []


def test_copy_index_matches_direct_search():
    prompt = prompts(544)["c"]
    state = FastCopyState(PromptBase(prompt), prompt[100])
    sequence = list(prompt) + [prompt[100]]
    for token in prompt[101:160] + [1, 2, 3, 1, 2]:
        assert state.lookup(2) == lookup_reference(sequence, 2)
        state.extend([token])
        sequence.append(token)


def test_fused_admission_rejects_prompts_of_another_length():
    engine = magicdec_cpu.make_engine(batch=BATCH, capacity=544 + 480)
    adapter = MagicDecAdapter(engine)
    init_slots(adapter, 544)
    with pytest.raises(ValueError, match="length"):
        FusedAdmission(adapter, {**prompts(544), "f": [1] * 416}, chunk=128)


def tokens(cache, first_page, pages, count):
    """The first ``count`` tokens of K and V from ``pages`` pages starting at ``first_page``."""
    block = cache[first_page : first_page + pages]
    return block.permute(1, 0, 2, 3, 4).reshape(2, -1, *cache.shape[3:])[:, :count]


@pytest.mark.parametrize(
    "backend_type, drafter, options",
    [
        (StallingAdmission, "model_g3", {}),
        (FusedAdmission, "model_g3", {"chunk": 128}),
        (FusedAdmission, "hybrid_switch", {"chunk": 128}),
        (DraftCookingAdmission, "model_g3", {"chunk": 128, "draft_chunk": 128}),
    ],
)
def test_draft_cache_holds_the_target_kv_of_every_kept_token(backend_type, drafter, options):
    """Outputs cannot show a drafting bug (verification corrects any draft), so check the
    draft cache itself: after each commit, every running request's draft tokens past the
    SnapKV selection are exactly its target K/V past the prompt."""
    prefix = 544
    engine = magicdec_cpu.make_engine(batch=BATCH, capacity=prefix + 480)
    adapter = MagicDecAdapter(engine)
    init_slots(adapter, prefix)
    backend = backend_type(adapter, prompts(prefix), **options)
    pages, budget, checked = adapter.pages, engine.draft_budget, []
    commit = backend.commit

    def checked_commit(before, counts):
        commit(before, counts)
        for row, length in enumerate(pages.lengths()):
            if row in getattr(backend, "cooking", {}) or pages.prefix[row] != prefix:
                continue
            for layer in engine.model.layers:
                cache = layer.attention.kv_cache
                stride = engine.max_num_pages_per_request
                target = tokens(cache.kv_cache, row * stride, stride, length)[:, prefix:]
                draft = tokens(
                    cache.draft_cache,
                    row * pages.draft_stride,
                    pages.draft_stride,
                    budget + length - prefix,
                )[:, budget:]
                assert torch.equal(target, draft)
            checked.append(row)

    backend.commit = checked_commit
    run_stream(
        backend,
        STREAM,
        capacity=BATCH,
        drafter=DRAFTERS[drafter],
        max_new_tokens=LIMITS,
        bases=prompt_bases(prompts(prefix)),
    )
    assert len(checked) > 20


@pytest.mark.parametrize("backend_type", [FusedAdmission, DraftCookingAdmission])
def test_cooked_request_gets_the_caches_of_a_native_prefill(backend_type):
    """A prompt prefilled in chunks inside rounds ends with the target cache and SnapKV
    selection that MagicDec's own prefill builds for it."""
    prefix, prompt = 544, prompts(544)["c"]
    engine = magicdec_cpu.make_engine(batch=BATCH, capacity=prefix + 480)
    adapter = MagicDecAdapter(engine)
    init_slots(adapter, prefix)
    backend = backend_type(adapter, {"c": prompt}, chunk=128)
    run_stream(backend, ["c"], capacity=BATCH, drafter=DRAFTERS["model_g3"], max_new_tokens=1)
    native = magicdec_cpu.make_engine(batch=1, capacity=prefix + 480)
    MagicDecAdapter(native).prefill([prompt])
    budget, stride = engine.draft_budget, engine.max_num_pages_per_request
    for cooked, reference in zip(engine.model.layers, native.model.layers):
        a, b = cooked.attention.kv_cache, reference.attention.kv_cache
        assert torch.equal(
            tokens(a.kv_cache, 0, stride, prefix), tokens(b.kv_cache, 0, stride, prefix)
        )
        assert torch.equal(
            tokens(a.draft_cache, 0, adapter.pages.draft_stride, budget),
            tokens(b.draft_cache, 0, adapter.pages.draft_stride, budget),
        )
