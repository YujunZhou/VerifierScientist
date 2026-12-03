"""Merge per-domain train_r datasets into one v08 training set.

build_dataset.py emits one parquet + tool config per domain because the 0.4
rollout raised KeyError for any registered tool missing from a sample's
``tools_kwargs``. The 0.8 agent loop dropped that constraint
(``tools_kwargs.get(tool_name, {})``) and added per-sample tool selection:
``extra_info.tool_selection`` filters the globally registered tools per row,
so a merged multi-domain parquet can train one model while every episode
still sees exactly its own domain's tool surface (same as the oai baseline).

This script:
- concatenates the per-domain parquets into one shuffled train parquet;
- sets each row's ``extra_info.tool_selection`` to its domain's tool names;
- widens each row's ``tools_kwargs`` to the union key set (identical struct
  schema for every row, so pyarrow does not null-pad nested fields);
- emits a union tool config in the v08 format (HarnessAuditToolV08 +
  ``config: {type: native}``), first schema wins for the shared
  ``delegate_to_agent`` entry (the model only renders its own selection).

  python scripts/build_train_r_v08.py            # data/train_r -> data/train_r_v08
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import pandas as pd
import yaml

V08_TOOL_CLASS = "ha_verl.tool_v08.HarnessAuditToolV08"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=None, help="default: <repo>/data/train_r")
    ap.add_argument("--out", default=None, help="default: <src>_v08")
    ap.add_argument("--seed", type=int, default=17)
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    src = Path(args.src or root / "data" / "train_r")
    out = Path(args.out or (src.parent / f"{src.name}_v08"))
    out.mkdir(parents=True, exist_ok=True)

    manifest = json.load(open(src / "manifest.json"))
    domains = [d["domain"] for d in manifest["domains"]]

    tool_names_by_domain: dict[str, list[str]] = {}
    schema_by_name: dict[str, dict] = {}
    for domain in domains:
        cfg = yaml.safe_load(open(src / f"{domain}_tool_config.yaml"))
        names = []
        for entry in cfg["tools"]:
            fn = entry["tool_schema"]["function"]
            names.append(fn["name"])
            schema_by_name.setdefault(fn["name"], entry["tool_schema"])
        tool_names_by_domain[domain] = names

    union_names = sorted(schema_by_name)

    frames = []
    for domain in domains:
        df = pd.read_parquet(src / f"{domain}.parquet")
        own = tool_names_by_domain[domain]

        def _widen(extra, own=own):
            extra = dict(extra)
            base = dict(extra["tools_kwargs"])
            # every row's create_kwargs are identical within a task; reuse them
            # for the union keys so the struct schema is uniform across domains.
            proto = next(iter(base.values()))
            extra["tools_kwargs"] = {
                name: dict(base.get(name) or proto) for name in union_names
            }
            extra["tool_selection"] = list(own)
            return extra

        df["extra_info"] = df["extra_info"].map(_widen)
        frames.append(df)

    merged = pd.concat(frames, ignore_index=True)
    merged = merged.sample(frac=1.0, random_state=args.seed).reset_index(drop=True)
    parquet_path = out / "train_r.parquet"
    merged.to_parquet(parquet_path, index=False)

    tool_config = {
        "tools": [
            {
                "class_name": V08_TOOL_CLASS,
                "config": {"type": "native"},
                "tool_schema": schema_by_name[name],
            }
            for name in union_names
        ]
    }
    config_path = out / "train_r_tool_config.yaml"
    with open(config_path, "w") as f:
        yaml.safe_dump(tool_config, f, sort_keys=False, width=10**6)

    summary = {
        "n_rows": len(merged),
        "n_union_tools": len(union_names),
        "per_domain": {d: len(tool_names_by_domain[d]) for d in domains},
        "parquet": str(parquet_path),
        "tool_config": str(config_path),
    }
    with open(out / "manifest.json", "w") as f:
        json.dump({**manifest, "v08_merge": summary}, f, indent=2)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
