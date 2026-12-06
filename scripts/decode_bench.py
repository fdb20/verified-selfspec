"""Time full-KV decoding against self-speculation on one static batch.

    python scripts/decode_bench.py --checkpoint CKPT/Qwen2.5-7B-Instruct-1M \
        --context 130848 --batch 4 --gamma 3 7 --budget 2049 --single-prefill --out run.json

Prompts are the first ``--context`` tokens of the long PG-19 books (``lckv.data``), or
token rows from ``--prompts``. Full KV and speculation each get their own engine. Every
configuration is warmed up once and then timed ``--samples`` times; a sample is a prefill
and a decode, each between device synchronizations. Every request decodes exactly
``--new-tokens`` tokens (EOS ignored), so both modes do the same work. The decode speedup
is the full-KV decode time over the speculative one (medians).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import time

import torch

from lckv import lm_head_rows
from lckv.data import book_prompts, load_prompts
from lckv.decoding import decode_full, decode_speculative
from lckv.engine import MAGICDEC_COMMIT, cuda_memory, in_own_process, load_engine
from lckv.magicdec_adapter import MagicDecAdapter
from lckv.single_prefill import install_single_prefill


class PhaseTimer:
    """Records prefill time and starts the decode clock when prefill returns."""

    def __init__(self, backend):
        self.backend = backend
        self.prefill_s = self.decode_started = None

    def __getattr__(self, name):
        return getattr(self.backend, name)

    def prefill(self, prompts):
        torch.cuda.synchronize()
        started = time.perf_counter()
        first = self.backend.prefill(prompts)
        torch.cuda.synchronize()
        self.decode_started = time.perf_counter()
        self.prefill_s = self.decode_started - started
        return first


def run_sample(adapter, prompts, args, gamma):
    timer = PhaseTimer(adapter)
    options = {"max_new_tokens": args.new_tokens}
    if gamma is None:
        result = decode_full(timer, prompts, **options)
    else:
        result = decode_speculative(timer, prompts, gamma=gamma, **options)
    torch.cuda.synchronize()
    result.update(prefill_s=timer.prefill_s, decode_s=time.perf_counter() - timer.decode_started)
    return result


def summarize(samples, gamma):
    last = samples[-1]
    out = {
        "gamma": gamma,
        "prefill_s": [s["prefill_s"] for s in samples],
        "decode_s": [s["decode_s"] for s in samples],
        "decode_s_median": statistics.median(s["decode_s"] for s in samples),
        "token_ids": last["token_ids"],
        "same_tokens_every_sample": all(s["token_ids"] == last["token_ids"] for s in samples),
    }
    if gamma is None:
        out["rounds"] = last["steps"]
    else:
        rounds = last["rounds"]
        out["rounds"] = len(rounds)
        # Requests that have finished still take part in a round but emit nothing.
        out["accepted"] = sum(sum(r[2]) for r in rounds)
        out["proposed"] = sum(r[0] for r in rounds for count in r[1] if count)
        # A static batch advances at its slowest request: decoded tokens per round.
        decoded = max(len(row) for row in last["token_ids"]) - 1
        out["tokens_per_round"] = decoded / len(rounds)
    return out


def run_engine(args, prompts, gammas):
    """Warm up and time every gamma in ``gammas`` (``[None]``: full KV) on one engine.

    Runs in its own process (``lckv.engine.in_own_process``).
    """
    speculative = gammas != [None]
    capacity = -(-(args.context + args.new_tokens + max(g or 0 for g in gammas) + 1) // 128) * 128
    engine = load_engine(
        args.checkpoint,
        batch_size=len(prompts),
        max_length=capacity,
        draft_budget=args.budget if speculative else None,
    )
    if args.single_prefill:
        install_single_prefill(engine)
    if args.lm_head == "needed":
        lm_head_rows.install(engine)
    adapter = MagicDecAdapter(engine, verifier=args.verifier)
    samples = {gamma: [] for gamma in gammas}
    for gamma in gammas:
        run_sample(adapter, prompts, args, gamma)  # warm-up
    for index in range(args.samples):
        # Alternate the order of configurations from sample to sample.
        for gamma in gammas if index % 2 == 0 else gammas[::-1]:
            samples[gamma].append(run_sample(adapter, prompts, args, gamma))
    memory = cuda_memory(torch)
    return [dict(summarize(samples[g], g), memory=memory, capacity=capacity) for g in gammas]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--tokenizer", default="Qwen/Qwen2.5-7B-Instruct-1M")
    parser.add_argument("--prompts", help="JSON token rows instead of PG-19 books")
    parser.add_argument("--context", type=int, required=True)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--gamma", type=int, nargs="+", default=[3])
    parser.add_argument("--budget", type=int, default=2049)
    parser.add_argument("--new-tokens", type=int, default=128)
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--verifier", choices=("fast", "exact"), default="fast")
    parser.add_argument("--lm-head", choices=("all", "needed"), default="all")
    parser.add_argument("--single-prefill", action="store_true")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    if args.prompts:
        rows = load_prompts(args.prompts)
        rows = list(rows.values()) if isinstance(rows, dict) else rows
        prompts = [row[: args.context] for row in rows[: args.batch]]
    else:
        from transformers import AutoTokenizer

        prompts = book_prompts(
            AutoTokenizer.from_pretrained(args.tokenizer), args.context, args.batch
        )
    full, *_ = in_own_process(run_engine, args, prompts, [None])
    speculative = in_own_process(run_engine, args, prompts, args.gamma)
    for row in speculative:
        row["decode_speedup"] = full["decode_s_median"] / row["decode_s_median"]
        row["requests_identical_to_full_kv"] = sum(
            a == b for a, b in zip(row["token_ids"], full["token_ids"])
        )
    record = {
        "settings": vars(args),
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "magicdec_commit": MAGICDEC_COMMIT,
        "prompt_sha256": [
            hashlib.sha256(json.dumps(row, separators=(",", ":")).encode()).hexdigest()
            for row in prompts
        ],
        "full_kv": full,
        "speculative": speculative,
    }
    with open(args.out, "w") as f:
        json.dump(record, f, indent=1)
    print(f"full KV decode {full['decode_s_median']:.3f} s, {full['rounds']} steps")
    for row in speculative:
        print(
            f"gamma {row['gamma']}: decode {row['decode_s_median']:.3f} s, {row['rounds']} rounds,"
            f" speedup {row['decode_speedup']:.3f},"
            f" {row['requests_identical_to_full_kv']}/{len(prompts)} requests identical"
        )


if __name__ == "__main__":
    main()
