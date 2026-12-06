"""Download a Hugging Face checkpoint and convert it to MagicDec's ``model.pth``.

    python scripts/convert_checkpoint.py Qwen/Qwen2.5-7B-Instruct-1M --out /ckpt

MagicDec's converter takes the model's configuration from the directory name, so the
checkpoint lands in ``<out>/<model name>``. The exact configuration table of
``lckv.engine`` is installed first: MagicDec has no row for Qwen2.5-7B-Instruct-1M and
would otherwise convert it with the base model's RoPE base and norm epsilon.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from lckv.engine import use_exact_model_names


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("repo", help="e.g. Qwen/Qwen2.5-7B-Instruct-1M")
    parser.add_argument("--revision")
    parser.add_argument("--out", default="/ckpt")
    args = parser.parse_args()

    from huggingface_hub import snapshot_download
    from MagicDec.convert_hf_checkpoint import convert_hf_checkpoint
    from MagicDec.Engine.SnapKV import model, model_draft

    directory = Path(args.out) / args.repo.split("/")[-1]
    if (directory / "model.pth").exists():
        print(f"{directory / 'model.pth'} exists")
        return
    snapshot_download(args.repo, revision=args.revision, local_dir=directory)
    for module in (model, model_draft):
        use_exact_model_names(module)
    convert_hf_checkpoint(checkpoint_dir=directory, model_name=None)
    print(f"wrote {directory / 'model.pth'}")


if __name__ == "__main__":
    main()
