"""Serve one request stream with each admission policy and drafter, and time it end to end.

    python scripts/serve_bench.py --checkpoint CKPT/Qwen2.5-7B-Instruct-1M --context 32544 \
        --batch 12 --requests 32 --arms full_stalled full_fused spec_fused spec_cooked \
        copy_fused hybrid_fused --out serve.json

The stream is ``--requests`` windows of ``--context`` tokens from the long PG-19 books (or
``--prompts``: a JSON object {name: token row}, all the same length), each asked for an
output length spread evenly between ``--min-new-tokens`` and ``--max-new-tokens``. Every arm
serves the same stream with continuous batching (``lckv.stage3_stream``) on its own engine
and is timed from the first admission to the last token. Throughput is output tokens over
that time; each speculative arm is compared with ``full_stalled``, request by request.

Once the queue is empty, the stalled arms' rounds still compute slots whose request has
finished, which the fused arms' ragged calls skip; each record's ``work.idle_row_rounds``
says how often, and that share of a fused arm's gain over ``full_stalled`` comes from it.
"""

from __future__ import annotations

import argparse
import json
import time

import torch

from lckv import lm_head_rows
from lckv.data import book_windows, load_prompts
from lckv.draft_cooking import DraftCookingAdmission
from lckv.engine import MAGICDEC_COMMIT, cuda_memory, in_own_process, load_engine
from lckv.full_kv_fused import FullKVFusedAdmission, FullKVStalling
from lckv.fused_stream import FusedAdmission, StallingAdmission, init_slots
from lckv.hybrid_fused import DRAFTERS, prompt_bases
from lckv.magicdec_adapter import MagicDecAdapter
from lckv.single_prefill import install_single_prefill
from lckv.stage3_stream import run_stream

# arm: (speculative engine, backend, drafter)
ARMS = {
    "full_stalled": (False, "stalled", "model_g0"),
    "full_fused": (False, "fused", "model_g0"),
    "spec_stalled": (True, "stalled", "model_g3"),
    "spec_fused": (True, "fused", "model_g3"),
    "spec_cooked": (True, "cooked", "model_g3"),
    "spec_g5_cooked": (True, "cooked", "model_g5"),
    "copy_fused": (True, "copy", "copy_w15"),
    "hybrid_fused": (True, "copy", "hybrid_switch"),
    "hybrid_cooked": (True, "cooked", "hybrid_switch"),
}
DRAFTERS = {**DRAFTERS, "model_g0": {"kind": "model", "gamma": 0}}


def backend_for(kind, speculative, adapter, prompts, args):
    if kind == "stalled":
        return (StallingAdmission if speculative else FullKVStalling)(adapter, prompts)
    if kind in ("fused", "copy"):
        admission = FusedAdmission if speculative else FullKVFusedAdmission
        return admission(adapter, prompts, chunk=args.chunk)
    return DraftCookingAdmission(adapter, prompts, chunk=args.chunk, draft_chunk=args.chunk)


def run_arm(name, args, prompts, stream, limits, eos):
    """Serve the stream with one arm on a new engine (in its own process)."""
    speculative, kind, drafter = ARMS[name]
    drafter = DRAFTERS[drafter]
    # Room past the prompt for the longest output plus a verify, and for one chunk.
    room = max(max(limits) + 16, args.chunk)
    capacity = -(-(args.context + room) // 128) * 128
    engine = load_engine(
        args.checkpoint,
        batch_size=args.batch,
        max_length=capacity,
        draft_budget=args.budget if speculative else None,
    )
    if args.single_prefill:
        install_single_prefill(engine)
    if args.lm_head == "needed":
        lm_head_rows.install(engine)
    adapter = MagicDecAdapter(engine)
    # One short request first, untimed: the first calls in a process load kernels and
    # grow the allocator (about 4% of a fused run when they were timed).
    init_slots(adapter, args.context)
    warm = (FusedAdmission if speculative else FullKVFusedAdmission)(
        adapter, {stream[0]: prompts[stream[0]]}, chunk=args.chunk
    )
    warm_drafter = {"kind": "model", "gamma": 3 if speculative else 0}
    run_stream(warm, stream[:1], capacity=args.batch, drafter=warm_drafter, max_new_tokens=8)
    init_slots(adapter, args.context)
    backend = backend_for(kind, speculative, adapter, prompts, args)
    bases = None
    if drafter["kind"] != "model":  # the prompt index is built before timing
        bases = prompt_bases({document: prompts[document] for document in set(stream)})
    torch.cuda.synchronize()
    started = time.perf_counter()
    result = run_stream(
        backend,
        stream,
        capacity=args.batch,
        drafter=drafter,
        max_new_tokens=limits,
        eos_token_ids=eos,
        bases=bases,
    )
    torch.cuda.synchronize()
    wall = time.perf_counter() - started
    tokens = sum(len(r["token_ids"]) for r in result["requests"])
    record = {
        "arm": name,
        "wall_s": wall,
        "output_tokens": tokens,
        "tokens_per_s": tokens / wall,
        "work": result["work"],
        "backend_calls": dict(getattr(backend, "calls", {})),
        "requests": [
            {
                key: r[key]
                for key in (
                    "document",
                    "token_ids",
                    "termination",
                    "admitted_round",
                    "live_round",
                    "finished_round",
                    "accepted",
                    "proposed",
                )
            }
            for r in result["requests"]
        ],
        "memory": cuda_memory(torch),
    }
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--tokenizer", default="Qwen/Qwen2.5-7B-Instruct-1M")
    parser.add_argument("--prompts", help="JSON {name: token row} instead of PG-19 windows")
    parser.add_argument("--context", type=int, required=True, help="128k + 32 tokens")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--requests", type=int, default=32)
    parser.add_argument("--min-new-tokens", type=int, default=1500)
    parser.add_argument("--max-new-tokens", type=int, default=3000)
    parser.add_argument("--eos", type=int, nargs="*", default=[], help="default: ignore EOS")
    parser.add_argument("--arms", nargs="+", default=["full_stalled", "full_fused", "spec_cooked"])
    parser.add_argument("--chunk", type=int, default=256)
    parser.add_argument("--budget", type=int, default=2049)
    parser.add_argument("--lm-head", choices=("all", "needed"), default="needed")
    parser.add_argument("--single-prefill", action="store_true")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    if args.prompts:
        prompts = load_prompts(args.prompts)
    else:
        from transformers import AutoTokenizer

        prompts = book_windows(AutoTokenizer.from_pretrained(args.tokenizer), args.context)
    names = sorted(prompts)
    stream = [names[i % len(names)] for i in range(args.requests)]
    # Output lengths spread evenly over the range, in an order that mixes long and short.
    n, low, high = args.requests, args.min_new_tokens, args.max_new_tokens
    limits = [round(low + (high - low) * ((i * 7) % n) / max(n - 1, 1)) for i in range(n)]
    records = [
        in_own_process(run_arm, name, args, prompts, stream, limits, args.eos) for name in args.arms
    ]
    reference = next((r for r in records if r["arm"] == "full_stalled"), None)
    for record in records:
        if reference is not None:
            record["throughput_over_full_stalled"] = (
                record["tokens_per_s"] / reference["tokens_per_s"]
            )
            record["requests_identical_to_full_stalled"] = sum(
                a["token_ids"] == b["token_ids"]
                for a, b in zip(record["requests"], reference["requests"])
            )
        print(
            f"{record['arm']:16s} {record['wall_s']:8.1f} s  {record['tokens_per_s']:8.1f} tok/s"
            + (f"  {record['throughput_over_full_stalled']:.3f}x" if reference else "")
        )
    with open(args.out, "w") as f:
        json.dump(
            {
                "settings": vars(args),
                "gpu": torch.cuda.get_device_name(),
                "magicdec_commit": MAGICDEC_COMMIT,
                "stream": stream,
                "max_new_tokens": limits,
                "arms": records,
            },
            f,
            indent=1,
        )


if __name__ == "__main__":
    main()
