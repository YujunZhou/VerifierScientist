"""Download a model to a local snapshot path and verify it loads.

Needed because transformers 4.51.1 in this env cannot resolve a model by repo id
against huggingface_hub 0.36.0 -- `AutoConfig.from_pretrained("Qwen/Qwen3-4B")`
fails with "Unrecognized model" even though the published config.json has
`model_type: qwen3`. From a local directory it loads fine, so every model path
handed to verl must be a snapshot directory.

  python scripts/fetch_model.py --model Qwen/Qwen3-4B
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

DEFAULT_HF_HOME = Path(__file__).resolve().parents[2] / "workAmazon" / "hf"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--hf-home", default=None)
    ap.add_argument("--tokenizer-only", action="store_true")
    args = ap.parse_args()

    hf_home = Path(args.hf_home or os.environ.get("HF_HOME") or DEFAULT_HF_HOME)
    if not hf_home.exists():
        # The inherited HF_HOME points at a deleted /scratch365 tree.
        hf_home = DEFAULT_HF_HOME
    os.environ["HF_HOME"] = str(hf_home)
    os.environ["HUGGINGFACE_HUB_CACHE"] = str(hf_home / "hub")

    from huggingface_hub import snapshot_download

    # *.jinja: transformers 5.x models (Qwen3.5+) ship the chat template as a
    # standalone chat_template.jinja instead of inside tokenizer_config.json;
    # without it the processor's apply_chat_template raises and verl filters
    # out every sample (job 1339385).
    patterns = ["*.json", "*.txt", "*.jinja", "tokenizer*"]
    if not args.tokenizer_only:
        patterns += ["*.safetensors", "*.model"]

    print(f"downloading {args.model} -> {hf_home}/hub", flush=True)
    path = snapshot_download(args.model, allow_patterns=patterns)
    print(f"snapshot: {path}")

    from transformers import AutoConfig, AutoTokenizer

    cfg = AutoConfig.from_pretrained(path)
    tok = AutoTokenizer.from_pretrained(path)
    print(f"model_type={cfg.model_type}  arch={cfg.architectures}  "
          f"max_pos={getattr(cfg, 'max_position_embeddings', '?')}")
    print(f"tokenizer={tok.__class__.__name__}  vocab={len(tok)}")
    if not args.tokenizer_only:
        weights = list(Path(path).glob("*.safetensors"))
        print(f"weight shards: {len(weights)}")
        if not weights:
            print("WARNING: no weight files downloaded", file=sys.stderr)
            return 1

    print(f"\nMODEL_PATH={path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
