"""Planning model for larger models, two GPUs and a CPU-offloaded cache: fit and speed.

A model, not a measurement. For one configuration (instance, model, context, batch, where
the full KV cache lives, how many drafts a round makes and how many it keeps) it gives:

1. Fit: weights, full and draft KV caches and a fixed overhead per GPU (tensor parallelism
   divides weights and KV heads), and for an offloaded cache, host memory.
2. Speed: per-call times and tokens per second for full-KV decoding and self-speculation,
   and with the cache offloaded, both again with the cache reloaded over PCIe every round,
   either serially or overlapped with the draft calls (VeriCache's pipeline).
3. VeriCache's regime: 30 drafts per round with about 19 accepted, from a draft cache a
   quarter of the full one, compared with full KV on the GPU at the largest batch that fits
   there, as VeriCache compares.

Calibration: one RTX PRO 6000, Qwen2.5-7B, batch 4. A full-KV step takes 17.66 ms at 32K
and 32.78 ms at 128K, a draft call 13.6 ms and a gamma-3 verify 34.86 ms; a gamma-3 round
emits 3.02 tokens per request. Fitting step = W + K x requests x context gives W, the
per-step weight work, and K, the cost of reading one request's KV per 1K tokens. Other GPUs
and models scale W by weight bytes over memory bandwidth and K by KV bytes per token over
memory bandwidth; tensor parallelism splits both and adds two all-reduces per layer. PCIe
bandwidth per GPU: 24 GB/s on the L40S (the best we measured on Gen4) and 50 GB/s assumed on
the RTX PRO 6000 (Gen5, not measured).

    python -m lckv.two_gpu_plan            # the report's table, as JSON
"""

from __future__ import annotations

import dataclasses
import json
import sys

GB = 1e9

# Device memory, memory bandwidth (GB/s, vendor figures) and host link (GB/s per GPU, achieved).
GPUS = {
    "L40S": {"memory_gb": 48.0, "bandwidth": 864.0, "link": 24.0, "link_basis": "measured (Gen4)"},
    "RTX PRO 6000": {
        "memory_gb": 96.0,
        "bandwidth": 1597.0,
        "link": 50.0,
        "link_basis": "assumed (Gen5, unmeasured)",
    },
}
# Instances: GPUs, host memory (GiB), vCPUs (aws ec2 describe-instance-types, December 2), and
# on-demand $/h in us-east-1 (the project's configured figures for the 2xlarge sizes; third-party
# listings for the others, to be confirmed on AWS's page). The account's on-demand G-family quota
# is 8 vCPUs: only the 2xlarge sizes launch without a quota increase.
INSTANCES = {
    "g6e.2xlarge": {"gpu": "L40S", "gpus": 1, "host_gib": 64, "vcpus": 8, "usd": 2.25},
    "g6e.12xlarge": {"gpu": "L40S", "gpus": 4, "host_gib": 384, "vcpus": 48, "usd": 10.49},
    "g7e.2xlarge": {"gpu": "RTX PRO 6000", "gpus": 1, "host_gib": 64, "vcpus": 8, "usd": 3.36},
    "g7e.4xlarge": {"gpu": "RTX PRO 6000", "gpus": 1, "host_gib": 128, "vcpus": 16, "usd": None},
    "g7e.12xlarge": {"gpu": "RTX PRO 6000", "gpus": 2, "host_gib": 512, "vcpus": 48, "usd": 8.29},
}
QUOTA_VCPUS = 8
# Weights (GB, BF16), layers, query and KV heads (MagicDec's transformer_configs).
MODELS = {
    "Qwen2.5-7B": {"weights_gb": 15.2, "layers": 28, "kv_heads": 4, "q_heads": 28},
    "Qwen2.5-32B": {"weights_gb": 65.5, "layers": 64, "kv_heads": 8, "q_heads": 40},
    "Llama-3.1-70B": {"weights_gb": 141.1, "layers": 80, "kv_heads": 8, "q_heads": 64},
}
HEAD_DIM = 128

# Calibration: one RTX PRO 6000, Qwen2.5-7B, batch 4.
STEP_32K, STEP_128K = 17.66e-3, 32.78e-3
DRAFT_128K_B4, VERIFY_128K_B4 = 13.6e-3, 34.86e-3
TOKENS_PER_ROUND, GAMMA = 3.02, 3
K_RTX_7B = (STEP_128K - STEP_32K) / (4 * 96)  # seconds per row per 1K tokens of context
W_RTX_7B = STEP_32K - 4 * 32 * K_RTX_7B  # seconds of per-step weight work
# A draft call grows with batch: on the RTX PRO 6000 at 128K it went from 13.59 ms at batch 4
# to 15.44 ms at batch 10, 0.31 ms per request (applied on every GPU, not divided by tensor
# parallelism). The H100 at 32K grew faster, 0.75 ms per request (11.5 ms at batch 4, 20.5 ms
# at batch 16).
DRAFT_PER_ROW = (15.44e-3 - 13.59e-3) / 6
DRAFT_EXTRA = DRAFT_128K_B4 - W_RTX_7B - 4 * DRAFT_PER_ROW  # beyond weights and rows
VERIFY_EXTRA_PER_ROW = (VERIFY_128K_B4 - STEP_128K) / 4  # γ+1 queries over one row's cache
ALL_REDUCE_SECONDS = (15e-6, 40e-6)  # per all-reduce over PCIe peer-to-peer (assumed range)
DRAFT_BUDGET = 2049
ROOM = 3_168
OVERHEAD_GB = 6.0  # activations, workspaces, FlashInfer buffers, CUDA context (per GPU)
# VeriCache's regime (the project's reading of the paper): 30 tokens drafted per round, about 19
# accepted for Qwen-32B (23 for Llama-70B), from a draft cache a quarter of the full one (KVzip
# at 4x). SnapKV at budget 2,049 has shown 3.02 tokens per γ3 round here, and 0.53-0.61
# acceptance at γ15 in the November capacity probe: nowhere near this.
VERICACHE = {"gamma": 30, "tokens_per_round": 19.0, "draft_share": 0.25}


def kv_bytes_per_token(model):
    spec = MODELS[model]
    return spec["layers"] * spec["kv_heads"] * HEAD_DIM * 2 * 2


@dataclasses.dataclass(frozen=True)
class Config:
    instance: str
    model: str
    context: int  # prompt tokens
    batch: int
    gpus_used: int = 1
    offload: bool = False  # the full KV cache lives in host memory and is reloaded every round
    all_reduce: float = ALL_REDUCE_SECONDS[1]
    gamma: int = GAMMA  # draft calls per round
    tokens_per_round: float = TOKENS_PER_ROUND  # emitted per row per round
    draft_share: float = 0.0  # the draft cache as a share of the full cache (0: SnapKV's 2,049)

    @property
    def gpu(self):
        return GPUS[INSTANCES[self.instance]["gpu"]]


def fit(config, *, spec=True):
    """Memory per GPU and on the host, in GB, and whether each fits. ``spec=False``: full KV
    alone, no draft cache."""
    model, instance = MODELS[config.model], INSTANCES[config.instance]
    tp = config.gpus_used
    if tp > instance["gpus"]:
        raise ValueError("more GPUs than the instance has")
    if model["kv_heads"] % tp or model["q_heads"] % tp:
        raise ValueError("the heads do not divide over the GPUs")
    per_token = kv_bytes_per_token(config.model)
    full_kv = config.batch * (config.context + ROOM) * per_token / GB
    draft_kv = config.batch * (DRAFT_BUDGET + ROOM) * per_token / GB
    if config.draft_share:
        draft_kv = config.draft_share * full_kv
    # Offloaded: the GPU keeps a staging buffer for one row's full cache (reload streams row by
    # row) instead of the whole cache.
    resident_kv = (config.context + ROOM) * per_token / GB if config.offload else full_kv
    drafts = draft_kv if spec else 0.0
    per_gpu = (model["weights_gb"] + resident_kv + drafts) / tp + OVERHEAD_GB
    host = full_kv if config.offload else 0.0
    return {
        "per_gpu_gb": round(per_gpu, 1),
        "gpu_memory_gb": config.gpu["memory_gb"],
        "fits_gpu": per_gpu <= config.gpu["memory_gb"],
        "host_kv_gb": round(host, 1),
        "host_gib": instance["host_gib"],
        "fits_host": host <= 0.8 * instance["host_gib"] * 1.0737,  # GiB -> GB, 20% for the rest
        "vcpus": instance["vcpus"],
        "within_quota": instance["vcpus"] <= QUOTA_VCPUS,
    }


def max_batch(instance, model, context, gpus_used=1, offload=False, *, spec=True):
    """The largest batch that fits on the GPUs (and the host, if offloaded)."""
    best = 0
    for batch in range(1, 257):
        result = fit(Config(instance, model, context, batch, gpus_used, offload), spec=spec)
        if not (result["fits_gpu"] and result["fits_host"]):
            break
        best = batch
    return best


def speed(config):
    """Seconds per call and tokens per second for each decoding mode, from the calibration."""
    model = MODELS[config.model]
    scale_bw = GPUS["RTX PRO 6000"]["bandwidth"] / config.gpu["bandwidth"]
    tp = config.gpus_used
    ratio_kv = kv_bytes_per_token(config.model) / kv_bytes_per_token("Qwen2.5-7B")
    w = W_RTX_7B * model["weights_gb"] / MODELS["Qwen2.5-7B"]["weights_gb"] * scale_bw / tp
    k = K_RTX_7B * ratio_kv * scale_bw / tp
    comm = 0.0 if tp == 1 else 2 * model["layers"] * config.all_reduce
    kv_read = k * config.batch * config.context / 1024
    step = w + kv_read + comm
    draft = w + DRAFT_EXTRA * scale_bw / tp + DRAFT_PER_ROW * config.batch + comm
    draft += config.draft_share * kv_read
    verify = step + VERIFY_EXTRA_PER_ROW * ratio_kv * scale_bw / tp * config.batch
    tokens = config.batch * config.tokens_per_round
    out = {
        "step_ms": 1e3 * step,
        "draft_ms": 1e3 * draft,
        "verify_ms": 1e3 * verify,
        "full_kv_tps": config.batch / step,
        "spec_tps": tokens / (config.gamma * draft + verify),
    }
    out["spec_over_full"] = out["spec_tps"] / out["full_kv_tps"]
    if config.offload:
        reload = (
            config.batch
            * config.context
            * kv_bytes_per_token(config.model)
            / GB
            / (config.gpu["link"] * tp)
        )
        drafting = config.gamma * draft
        # Offloaded full KV reloads for every token; offloaded speculation once per round, with
        # the reload overlapped with the round's draft calls (VeriCache's pipeline) or not.
        out.update(
            reload_ms=1e3 * reload,
            hidden_share=min(1.0, drafting / reload),
            offloaded_full_tps=config.batch / (reload + step - kv_read),
            offloaded_spec_tps=tokens / (max(reload, drafting) + verify),
            offloaded_spec_serial_tps=tokens / (reload + drafting + verify),
        )
        out["offloaded_spec_over_offloaded_full"] = (
            out["offloaded_spec_tps"] / out["offloaded_full_tps"]
        )
        best = max_batch(config.instance, config.model, config.context, tp, spec=False)
        if best:
            onchip = speed(dataclasses.replace(config, batch=best, offload=False))["full_kv_tps"]
            out.update(
                best_onchip_full_batch=best,
                best_onchip_full_tps=onchip,
                offloaded_spec_over_best_onchip_full=out["offloaded_spec_tps"] / onchip,
            )
    return {key: round(value, 3) for key, value in out.items()}


SCENARIOS = (
    # (label, config): batch None = the largest that fits.
    (
        "one RTX, 7B, 128K, batch 8",
        {"instance": "g7e.2xlarge", "model": "Qwen2.5-7B", "context": 130_848, "batch": 8},
    ),
    (
        "two RTX, same batch",
        {
            "instance": "g7e.12xlarge",
            "model": "Qwen2.5-7B",
            "context": 130_848,
            "batch": 8,
            "gpus_used": 2,
        },
    ),
    (
        "two RTX, largest batch",
        {
            "instance": "g7e.12xlarge",
            "model": "Qwen2.5-7B",
            "context": 130_848,
            "batch": None,
            "gpus_used": 2,
        },
    ),
    (
        "two L40S (of four), largest batch",
        {
            "instance": "g6e.12xlarge",
            "model": "Qwen2.5-7B",
            "context": 130_848,
            "batch": None,
            "gpus_used": 2,
        },
    ),
    (
        "one RTX, 7B, KV offloaded (SnapKV drafting)",
        {
            "instance": "g7e.2xlarge",
            "model": "Qwen2.5-7B",
            "context": 130_848,
            "batch": 4,
            "offload": True,
        },
    ),
    (
        "two RTX, 7B, KV offloaded, batch 32",
        {
            "instance": "g7e.12xlarge",
            "model": "Qwen2.5-7B",
            "context": 130_848,
            "batch": 32,
            "gpus_used": 2,
            "offload": True,
        },
    ),
    (
        "two RTX, 70B, KV offloaded (SnapKV drafting)",
        {
            "instance": "g7e.12xlarge",
            "model": "Llama-3.1-70B",
            "context": 32_544,
            "batch": 8,
            "gpus_used": 2,
            "offload": True,
        },
    ),
    (
        "one RTX, 32B, offloaded, VeriCache drafting, 64 GiB host",
        dict(
            instance="g7e.2xlarge",
            model="Qwen2.5-32B",
            context=32_544,
            batch=4,
            offload=True,
            **VERICACHE,
        ),
    ),
    (
        "one RTX, 32B, offloaded, VeriCache drafting, 128 GiB host",
        dict(
            instance="g7e.4xlarge",
            model="Qwen2.5-32B",
            context=32_544,
            batch=6,
            offload=True,
            **VERICACHE,
        ),
    ),
    (
        "two RTX, 70B, offloaded, VeriCache drafting",
        dict(
            instance="g7e.12xlarge",
            model="Llama-3.1-70B",
            context=32_544,
            batch=8,
            gpus_used=2,
            offload=True,
            **VERICACHE,
        ),
    ),
    (
        "one RTX, 7B, offloaded, VeriCache drafting",
        dict(
            instance="g7e.2xlarge",
            model="Qwen2.5-7B",
            context=130_848,
            batch=4,
            offload=True,
            **VERICACHE,
        ),
    ),
)


def table():
    rows = []
    for label, values in SCENARIOS:
        values = dict(values)
        if values["batch"] is None:
            values["batch"] = max_batch(
                values["instance"],
                values["model"],
                values["context"],
                values.get("gpus_used", 1),
                values.get("offload", False),
            )
        config = Config(**values)
        rows.append(
            {"scenario": label, **dataclasses.asdict(config), **fit(config), **speed(config)}
        )
    return rows


def main():
    print(json.dumps(table(), indent=1))
    print(
        f"W={1e3 * W_RTX_7B:.2f} ms, K={1e3 * K_RTX_7B:.5f} ms per row per 1K tokens "
        "(RTX, Qwen2.5-7B)",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
