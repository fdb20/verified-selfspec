"""The benchmark scripts' logic, on the CPU engine."""

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path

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


def run_script(tmp_path, name, *arguments):
    """Run a script's ``main`` in a subprocess on the CPU engine; returns its record and
    the number of processes that built an engine."""
    root = Path(__file__).resolve().parents[1]
    log, out = tmp_path / "engines.txt", tmp_path / "out.json"
    env = dict(
        os.environ,
        LCKV_CPU_ENGINE=str(log),
        PYTHONPATH=os.pathsep.join([str(root / "tests" / "cpu_site"), str(root)]),
    )
    subprocess.run(
        [
            sys.executable,
            str(root / "scripts" / name),
            *arguments,
            "--checkpoint",
            "",
            "--out",
            str(out),
        ],
        env=env,
        check=True,
        capture_output=True,
    )
    engines = log.read_text().split()
    return json.loads(out.read_text()), len(engines), len(set(engines))


def test_decode_bench_main(tmp_path):
    prompts = tmp_path / "prompts.json"
    prompts.write_text(json.dumps(magicdec_cpu.prompts(batch=3, length=288)))
    record, engines, processes = run_script(
        tmp_path,
        "decode_bench.py",
        "--prompts",
        str(prompts),
        "--context",
        "288",
        "--batch",
        "3",
        "--gamma",
        "3",
        "7",
        "--budget",
        "129",
        "--new-tokens",
        "30",
        "--samples",
        "2",
        "--single-prefill",
    )
    assert engines == processes == 2
    assert [row["requests_identical_to_full_kv"] for row in record["speculative"]] == [3, 3]


def test_serve_bench_main(tmp_path):
    prompts = tmp_path / "prompts.json"
    rows = {
        name: magicdec_cpu.prompts(batch=1, length=544, seed=31 + i)[0]
        for i, name in enumerate("abcde")
    }
    prompts.write_text(json.dumps(rows))
    record, engines, processes = run_script(
        tmp_path,
        "serve_bench.py",
        "--prompts",
        str(prompts),
        "--context",
        "544",
        "--batch",
        "3",
        "--requests",
        "7",
        "--min-new-tokens",
        "5",
        "--max-new-tokens",
        "30",
        "--arms",
        "full_stalled",
        "spec_cooked",
        "hybrid_fused",
        "--chunk",
        "128",
        "--budget",
        "129",
    )
    assert engines == processes == 3
    assert [arm["requests_identical_to_full_stalled"] for arm in record["arms"]] == [7, 7, 7]
