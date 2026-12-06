# Self-speculative decoding from a compressed KV cache

Francis Tom, Krish Debroy, Soham Kumar. 11-868 LLM Systems, Carnegie Mellon University, fall 2026.

Long-context decoding reads the whole KV cache at every step. Self-speculation drafts
tokens with the same model reading a small SnapKV-compressed copy of the cache, then checks
them in one pass over the full cache, so the output is the model's own greedy output.
This repository is the engine behind our report: MagicDec's SnapKV self-speculation made to
run long requests correctly, a serving loop that keeps speculating while new prompts are
prefilled, drafters that need no model call, a CPU-offloaded full cache, and the cost model
that says when speculation pays.

It builds on two projects:

- **MagicDec** (Sadhukhan et al., [Infini-AI-Lab/MagicDec](https://github.com/Infini-AI-Lab/MagicDec),
  Apache 2.0) is the base engine. We use it unmodified at commit
  `09cd671c01bc87f7570d3243c46200a96f0fc0b4` and wrap it; nothing here patches its files.
- **VeriCache** (Yao et al., arXiv 2605.17613) verifies drafts from a lossy KV cache
  against the full cache kept in CPU memory. Our offloaded cache (`offload_*.py`) follows
  its design.

## What is in `lckv/`

| Module | What it does |
| --- | --- |
| `engine.py` | Loads MagicDec's engine; adds the Qwen2.5-7B-Instruct-1M configuration MagicDec lacks |
| `paged_cache.py` | Per-request page tables so requests grow past their prompt page and roll back rejected drafts |
| `snapkv_mask.py` | Optional fix to SnapKV's causal mask; MagicDec's original stays in place unless it is applied |
| `verification.py` | The greedy acceptance rule |
| `magicdec_adapter.py` | Prefill, draft, verify and commit as token lists over one engine |
| `canonical_projections.py`, `canonical_attention.py` | The bit-exact verifier: every projection and attention call in decode shape |
| `decoding.py` | Static-batch decoding, full KV or speculative |
| `stage3_stream.py` | Continuous batching: the serving round loop, with model, copy and hybrid drafters |
| `ragged_verify.py` | One verify call with a different number of positions per request |
| `fused_admission.py`, `fused_stream.py` | Prefill new prompts in chunks inside the running requests' verify calls; stalled admission as the baseline |
| `draft_cooking.py` | The same, inside the draft calls too |
| `full_kv_fused.py` | Full-KV decoding under the same serving loop and admission policies |
| `hybrid_fused.py` | Copy drafter (prompt lookup) and the switch hybrid |
| `lm_head_rows.py` | Compute the output head only where a prediction is read |
| `offload_store.py`, `offload_staging.py`, `offload_prefetch.py`, `offload_adapter.py` | Full cache in pinned CPU memory, reloaded layer by layer, with two-slot prefetch |
| `streamed_prefill.py` | Layer-major prefill, so the full cache never sits on the GPU |
| `single_prefill.py` | Per-request prefill attention, which avoids FlashInfer 0.1.6's merge race at 256K |
| `speedup_model.py` | The cost model and its per-GPU fit |
| `two_gpu_plan.py` | Planning model for larger models, two GPUs and an offloaded cache |
| `data.py` | PG-19 prompts |

## Setup

GPU runs used one of two stacks, both with MagicDec cloned at the commit above so that it
imports as `MagicDec`:

- **L4, L40S, A100, H100** (Modal): PyTorch 2.4.1 with CUDA 12.1, Transformers 4.46.3,
  FlashInfer 0.1.6. `env/modal_app.py` builds this image and runs any script on a Modal GPU.
- **RTX PRO 6000** (AWS): PyTorch 2.7.1 with CUDA 12.8 and FlashInfer 0.1.6 built from
  source for compute capability 12.0. `env/blackwell.def` is the Apptainer recipe.

MagicDec reads a converted checkpoint whose directory is named after the model:

```bash
python scripts/convert_checkpoint.py Qwen/Qwen2.5-7B-Instruct-1M --out /ckpt
```

The tests run MagicDec's own model and backend on CPU, with small reference implementations
of FlashInfer's kernels (`tests/magicdec_cpu.py`), and need only PyTorch:

```bash
pip install -e ".[test]" && pytest
```

## Running

Decode speedup on one static batch (the report's H100 128K row; four 130,848-token PG-19
prompts, 128 new tokens each, drafts from a 2,049-token SnapKV cache):

```bash
python scripts/decode_bench.py --checkpoint /ckpt/Qwen2.5-7B-Instruct-1M --context 130848 \
    --batch 4 --gamma 3 7 --budget 2049 --single-prefill --out h100-128k.json
```

The same run on Modal (the checkpoint volume is mounted at `/ckpt`; the record is saved locally):

```bash
modal run env/modal_app.py --gpu H100 --script decode_bench.py --save h100-128k.json \
    --args "--checkpoint /ckpt/Qwen2.5-7B-Instruct-1M --context 130848 --batch 4 \
            --gamma 3 7 --budget 2049 --single-prefill --out /tmp/out.json"
```

Serving one request stream with each admission policy and drafter:

```bash
python scripts/serve_bench.py --checkpoint /ckpt/Qwen2.5-7B-Instruct-1M --context 130848 \
    --batch 8 --requests 32 --arms full_stalled full_fused spec_cooked --single-prefill \
    --out serve-128k.json
```

The cost model, refitted per GPU from the measurements in `results/cost_model/` and scored
on the 89 held-out configurations (it prints 73 of 89 within 15%, and writes the report's
predicted-against-measured figure):

```bash
python scripts/score_cost_model.py --figure predicted.tex
python -m lckv.two_gpu_plan
```

## Results and history

The report's measurements were taken with the development version of this code, which also
holds every study's plans, workers, checks and raw result bundles. It is kept on the
branches of this repository:

| Branch | Commit | Contents |
| --- | --- | --- |
| `two-gpu-offload` | `f6b7de5` | Engine, serving, offload, 256K and planning-model code |
| `rtx-pro-6000-h100-cells` | `4261677` | RTX PRO 6000 and H100 long-context runs |
| `rtx-128k-throughput` | `70dc8d6` | RTX PRO 6000 serving runs at 128K |
| `report-evidence-2026-11-29` | `f789868` | Result bundles behind the cost model and the results report |

This version is a rewrite of that code for reading: the same algorithms, without the
study harnesses, run-time hash checks and per-call validation. On CPU it gives the
development version's outputs exactly: the same tokens, the same per-round draft and
acceptance counts and the same host cache bytes in all 132 cases we compared (static
decoding, serving with every admission policy and drafter, offload, and repeated prefills
on one engine). On an H100 it reproduces the report's 128K row (four 130,848-token prompts,
batch 4, draft lengths 3 and 7): the same prompts, the same output tokens for every request
and draft length, the same round counts (127, 43, 35), and decode speedups of 1.13x and
0.74x against the archived 1.09-1.17x and 0.74-0.81x (`results/gpu_check/h100-128k.json`).
