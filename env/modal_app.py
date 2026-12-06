"""Run a script from ``scripts/`` on a Modal GPU (L4, L40S, A100, H100).

    modal run env/modal_app.py --gpu H100 --script decode_bench.py \
        --args "--checkpoint /ckpt/Qwen2.5-7B-Instruct-1M --context 130848 --batch 4 \
                --gamma 3 7 --single-prefill --out /tmp/out.json" --save results/run.json

The image is the stack every Modal run used: PyTorch 2.4.1 (CUDA 12.1), Transformers 4.46.3,
the FlashInfer 0.1.6 wheel and MagicDec at its pinned commit. Checkpoints live on the
volume mounted at /ckpt (``scripts/convert_checkpoint.py`` fills it). Whatever the script
writes to ``/tmp/out.json`` is returned and saved locally with ``--save``.
"""

from __future__ import annotations

import shlex
import subprocess
from pathlib import Path

import modal

MAGICDEC_COMMIT = "09cd671c01bc87f7570d3243c46200a96f0fc0b4"
ROOT = Path(__file__).resolve().parents[1]

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "build-essential")
    .pip_install("torch==2.4.1", index_url="https://download.pytorch.org/whl/cu121")
    .pip_install(
        "transformers==4.46.3",
        "numpy==1.26.3",
        "protobuf",
        "sentencepiece",
        "datasets==2.16.1",
        "tiktoken",
        "packaging",
        "ninja",
        "einops",
        "safetensors",
        "pyyaml",
        "tqdm",
        "huggingface_hub",
        "pyarrow==25.0.1",  # the last release that runs with NumPy 1.26
    )
    .run_commands(
        "pip install --no-deps flashinfer==0.1.6 -i https://flashinfer.ai/whl/cu121/torch2.4/",
        "git clone --no-checkout https://github.com/Infini-AI-Lab/MagicDec /root/MagicDec",
        f"git -C /root/MagicDec checkout --detach {MAGICDEC_COMMIT}",
    )
    .env({"PYTHONPATH": "/root:/root/project"})
    .add_local_dir(ROOT / "lckv", "/root/project/lckv")
    .add_local_dir(ROOT / "scripts", "/root/project/scripts")
)
app = modal.App("lckv-bench", image=image)
volume = modal.Volume.from_name("magicdec-ckpt", create_if_missing=True)


@app.function(gpu="H100", volumes={"/ckpt": volume}, timeout=6 * 3600, cpu=8, memory=65536)
def run(script: str, argv: list[str]) -> str:
    subprocess.run(["python", f"/root/project/scripts/{script}", *argv], check=True)
    volume.commit()
    out = Path("/tmp/out.json")
    return out.read_text() if out.exists() else ""


@app.local_entrypoint()
def main(script: str, args: str = "", gpu: str = "H100", save: str = ""):
    text = run.with_options(gpu=gpu).remote(script, shlex.split(args))
    if save and text:
        Path(save).parent.mkdir(parents=True, exist_ok=True)
        Path(save).write_text(text)
        print(f"saved {save}")
