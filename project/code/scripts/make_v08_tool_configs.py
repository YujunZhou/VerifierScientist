"""Derive verl-0.8 tool configs from the existing per-domain ones.

The 0.8 tool-config yaml format is unchanged; only the tool class differs
(agent-loop lifecycle, see ha_verl/tool_v08.py). Parquets are reused as-is —
`extra_info.tools_kwargs` / `need_tools_kwargs` still drive the agent loop.

Usage:
    python scripts/make_v08_tool_configs.py [--src data/test] [--dst data/test_v08]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

OLD_CLASS = "ha_verl.tool.HarnessAuditTool"
NEW_CLASS = "ha_verl.tool_v08.HarnessAuditToolV08"


def main() -> None:
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--src", default=str(root / "data" / "test"))
    ap.add_argument("--dst", default=str(root / "data" / "test_v08"))
    args = ap.parse_args()

    src, dst = Path(args.src), Path(args.dst)
    dst.mkdir(parents=True, exist_ok=True)

    configs = sorted(src.glob("*_tool_config.yaml"))
    if not configs:
        raise SystemExit(f"no *_tool_config.yaml under {src}")
    for path in configs:
        cfg = yaml.safe_load(path.read_text())
        n = 0
        for tool in cfg.get("tools", []):
            if tool.get("class_name") == OLD_CLASS:
                tool["class_name"] = NEW_CLASS
                n += 1
            # verl 0.8's initialize_tools_from_config requires config.type
            # (ToolType enum; "native" is the BaseTool path).
            tool.setdefault("config", {})
            tool["config"]["type"] = "native"
        out = dst / path.name
        out.write_text(yaml.safe_dump(cfg, sort_keys=False, width=10**6))
        print(f"{out.name}: {n} tools -> {NEW_CLASS}")

    manifest = src / "manifest.json"
    if manifest.exists():
        (dst / "manifest.json").write_text(manifest.read_text())
        print("copied manifest.json")


if __name__ == "__main__":
    main()
