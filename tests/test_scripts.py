"""The benchmark scripts' logic, on the CPU engine."""

import argparse
import math

import decode_bench
import magicdec_cpu
import serve_bench
import torch

from lckv.engine import in_own_process


def cpu_engine(checkpoint_dir, *, batch_size, max_length, draft_budget=None, **_):
    return magicdec_cpu.make_engine(
        spec=draft_budget is not None,
        batch=batch_size,
        capacity=max_length,
        budget=draft_budget or 0,
    )


def patch(monkeypatch, module):
    monkeypatch.setattr(module, "load_engine", cpu_engine)
    monkeypatch.setattr(module, "cuda_memory", lambda torch: {})
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *args, **kwargs: None)


def test_engines_run_in_their_own_process():
    assert in_own_process(math.factorial, 10) == 3628800


def test_decode_bench_times_full_kv_and_speculation(monkeypatch):
    patch(monkeypatch, decode_bench)
    args = argparse.Namespace(
        checkpoint="",
        context=288,
        new_tokens=30,
        budget=129,
        samples=2,
        verifier="exact",
        lm_head="needed",
        single_prefill=True,
    )
    prompts = magicdec_cpu.prompts(batch=3, length=288)
    (full,) = decode_bench.run_engine(args, prompts, [None])
    speculative = decode_bench.run_engine(args, prompts, [3, 7])
    assert full["rounds"] == 29 and len(full["decode_s"]) == 2
    for row in speculative:
        assert row["token_ids"] == full["token_ids"] and row["same_tokens_every_sample"]
        assert row["accepted"] <= row["proposed"]


def test_serve_bench_arms_serve_the_full_kv_tokens(monkeypatch):
    patch(monkeypatch, serve_bench)
    args = argparse.Namespace(
        checkpoint="",
        context=544,
        batch=3,
        chunk=128,
        budget=129,
        lm_head="needed",
        single_prefill=True,
    )
    prompts = {}
    for index, name in enumerate("abcde"):
        row = magicdec_cpu.prompts(batch=1, length=544, seed=31 + index)[0]
        prompts[name] = row
    stream, limits = list("abcdeacbd"), [5, 36, 27, 18, 9, 40, 31, 22, 14]
    records = {
        arm: serve_bench.run_arm(arm, args, prompts, stream, limits, [])
        for arm in ("full_stalled", "spec_cooked", "hybrid_fused")
    }
    expected = [r["token_ids"] for r in records["full_stalled"]["requests"]]
    for record in records.values():
        assert [r["token_ids"] for r in record["requests"]] == expected
