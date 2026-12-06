"""Load MagicDec's SnapKV engine.

MagicDec (https://github.com/Infini-AI-Lab/MagicDec) is used unmodified at the commit
below; clone it so that it imports as the package ``MagicDec``. A checkpoint directory
holds MagicDec's converted ``model.pth`` and is named after the model, because MagicDec
picks the model's configuration from that name.
"""

from __future__ import annotations

import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

MAGICDEC_COMMIT = "09cd671c01bc87f7570d3243c46200a96f0fc0b4"

# MagicDec's configuration table has no row for the long-context model, and its name
# lookup falls back to the longest key contained in the name. Qwen2.5-7B-Instruct-1M
# would load with the base model's row (RoPE base 1e6 instead of 1e7, norm epsilon 1e-6
# instead of 1e-5): the shapes match, so only the outputs are wrong. Values are from the
# model's config.json.
EXTRA_CONFIGS = {
    "Qwen2.5-7B-Instruct-1M": dict(
        block_size=1010000,
        n_layer=28,
        n_head=28,
        n_local_heads=4,
        dim=3584,
        intermediate_size=18944,
        vocab_size=152064,
        rope_base=10000000.0,
        qkv_bias=True,
        norm_eps=1e-5,
    ),
}


def use_exact_model_names(module):
    """Add EXTRA_CONFIGS to a MagicDec model module and make name lookup exact."""
    table = module.transformer_configs
    table.update({name: dict(row) for name, row in EXTRA_CONFIGS.items()})

    def from_name(cls, name):
        matches = [key for key in table if key.lower() == str(name).lower()]
        if len(matches) != 1:
            raise KeyError(f"MagicDec has no configuration named {name!r}")
        return cls(**table[matches[0]])

    module.ModelArgs.from_name = classmethod(from_name)


def load_engine(
    checkpoint_dir, *, batch_size, max_length, draft_budget=None, seed=123, device="cuda:0"
):
    """A MagicDec engine with caches for ``batch_size`` requests of ``max_length`` tokens.

    With ``draft_budget`` set, the engine is speculative: each request also gets a SnapKV
    draft cache of that many prompt tokens. Without it, the engine decodes with the full
    cache only.
    """
    import torch
    from MagicDec.Engine.SnapKV import model, model_draft
    from MagicDec.Engine.SnapKV.backend import LMBackend
    from MagicDec.Engine.utils import setup_seed

    for module in (model, model_draft):
        use_exact_model_names(module)
    setup_seed(seed)
    speculative = draft_budget is not None
    engine = LMBackend(
        dtype=torch.bfloat16, device=device, **({"draft_dec_len": 1} if speculative else {})
    )
    engine.load_model(Path(checkpoint_dir) / "model.pth", use_tp=False, rank_group=[0])
    engine.model.eval()
    engine.setup_caches(
        max_batch_size=batch_size, max_seq_length=max_length, draft_budget=draft_budget or 0
    )
    return engine


def cuda_memory(torch):
    """Allocator and driver memory counters, in bytes."""
    torch.cuda.synchronize()
    free, total = torch.cuda.mem_get_info()
    return {
        "free": free,
        "total": total,
        "allocated": torch.cuda.memory_allocated(),
        "reserved": torch.cuda.memory_reserved(),
        "peak_allocated": torch.cuda.max_memory_allocated(),
    }


def in_own_process(function, *args):
    """Run ``function(*args)`` in a fresh process and return its result.

    MagicDec's ``setup_caches`` registers global custom operators whose kernels capture
    the engine (``mylib::target_decode`` and others), so a process can set up only one
    engine. Scripts that compare engines run each one this way.
    """
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=1, mp_context=context) as pool:
        return pool.submit(function, *args).result()
