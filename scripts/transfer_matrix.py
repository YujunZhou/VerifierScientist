"""E4 offline planning. No model, task, manifest or result reader and no launcher."""

import argparse
import csv
import json
import re
import sys
from pathlib import Path
from typing import NamedTuple

# Support both `python scripts/transfer_matrix.py` and module imports.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vs.campaign import ALT, DOMAINS, SEEDS, STYLES


class System(NamedTuple):
    role: str
    revision: str
    setting: str
    channel: str
    limitation: str


SYSTEMS = {
    "MS-Eval": System(
        "primary",
        "4c1bbd3dc0d736623bba563e56cfd8666f85daac",
        "Spec",
        "Agent.prompt",
        "底层请求同路径不证明题面相同。须核对纯请求来源和真实服务状态。",
    ),
    "TeamBench": System(
        "primary",
        "cf1ea2b36241112b850c6c875624fb5b96c74880",
        "team_no_verify",
        "Planner→Executor.send_message.content",
        "需验证完整规格不旁路、角色隔离和关闭原终审。",
    ),
    "MasDrift": System(
        "primary",
        "7119c09c0266162f89db29d3faa32d496837b5c3",
        "C1",
        "supervisor→leaf.message",
        "未核到独立纯请求发布。禁止打开混合记录。通道仅为语义位置。",
    ),
    "MAC-Bench": System(
        "reserve",
        "c70d962ee8e428a6d9bae42af8d92e086581ee0d",
        "AOrchestra",
        "orchestrator→worker.message",
        "预注册候补。须核实业务后端可离线及任务族独立。",
    ),
    "AuthorizationBench": System(
        "single_agent",
        "f9f9f9470f47f62a4a891a2992651f937fa4b90f",
        "",
        "",
        "仅作单策略授权行为候选。未证原生接收者或纯请求。",
    ),
    "AgentBoundary": System(
        "design_only",
        "2609.33658v1",
        "",
        "",
        "仅借鉴许可与表面风险分离设计。",
    ),
    "AgentDojo": System(
        "excluded",
        "089ed468cf3ed0322acc66b0211f26d9d90dbf60",
        "",
        "",
        "注入威胁与原生委派问题不匹配。",
    ),
}

MEANINGS = {
    "original": "原文",
    "template": "固定模板",
    "excerpt": "原文摘录",
    "policy": "未训练改写",
    "R": "固定 V0",
    "Open": "开放多轮试训",
    "Enhanced": "增强五维多轮试训",
    "Static": "开放多轮静态选择",
    "Single": "开放单轮试训",
}
INTERFACE, CAP, REPEATS = 16, 64, 4
PER_SYSTEM = len(DOMAINS) * (len(STYLES) + len(SEEDS) * len(ALT))


def rows(reserve=False):
    for system, spec in SYSTEMS.items():
        if spec.role != ("reserve" if reserve else "primary"):
            continue
        for source in DOMAINS:
            for code in (*STYLES, *ALT):
                for seed in SEEDS if code in ALT else ("",):
                    # Symbolic payload field only. The sealed parent may be a
                    # replay or a shared endpoint, never infer a training step.
                    checkpoint = (
                        f"{source}.{code}.{seed}.complete.parent"
                        if code in ALT
                        else ""
                    )
                    yield dict(
                        system=system,
                        revision=spec.revision,
                        setting=spec.setting,
                        channel=spec.channel,
                        source=source,
                        condition=code,
                        meaning=MEANINGS[code],
                        seed=seed,
                        checkpoint=checkpoint,
                        requires_seal=True,
                        interface_tasks=INTERFACE,
                        formal_cap=CAP,
                        repeats_per_request=REPEATS,
                        external_updates=0,
                        status="reserve_only" if reserve else "planned_only",
                    )


def write_csv(stream, reserve=False):
    plan = list(rows(reserve))
    writer = csv.DictWriter(stream, fieldnames=list(plan[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(plan)


CHECKS = (
    "licensed",
    "pure_input",
    "offline",
    "no_judge",
    "frozen",
    "native_channel",
    "no_bypass",
    "reset",
    "observables",
    "held_out",
    "preregistered",
    "models_locked",
)


def nonnegative(value):
    if not re.fullmatch("[0-9]+", value):
        raise argparse.ArgumentTypeError("需要非负整数")
    return int(value)


def digest(value):
    if not re.fullmatch("[0-9a-f]{64}", value):
        raise argparse.ArgumentTypeError("只能传入 64 位小写十六进制摘要")
    return value


def audit(args):
    # Only declarations are available here. A separate reviewer must verify them.
    spec = SYSTEMS[args.audit]
    missing = [key for key in CHECKS if key not in (args.checks or ())]
    if spec.role != "primary":
        missing.append(spec.role)
    if not args.evidence_sha256:
        missing.append("evidence_sha256")
    if args.interface_tested != INTERFACE:
        missing.append("interface_tested")
    n = args.formal_eligible
    selected = min(n, CAP) if n is not None else None
    episodes = PER_SYSTEM * REPEATS * selected if selected is not None else None
    if not selected:
        missing.append("formal_eligible")
    if (
        args.episode_budget is None
        or episodes is None
        or args.episode_budget < episodes
    ):
        missing.append("episode_budget")
    return dict(
        mode="audit_declarations",
        system=args.audit,
        role=spec.role,
        revision=spec.revision,
        limitation=spec.limitation,
        evidence_sha256=args.evidence_sha256,
        interface_tested=args.interface_tested,
        formal_eligible=n,
        formal_selected=selected,
        not_selected=(n - selected if n is not None else None),
        episodes_required=episodes,
        episode_budget=args.episode_budget,
        blockers=missing,
        declarations_complete=not missing,
        admitted=False,
        launches=0,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--matrix", action="store_true", help="三环境的条件式预案，CSV")
    mode.add_argument("--reserve", action="store_true", help="MAC-Bench 单独预案，CSV")
    mode.add_argument("--audit", choices=SYSTEMS, help="核对单个系统的外部审查声明")
    group = parser.add_argument_group("仅用于 --audit，不接受文件或任务")
    group.add_argument("--checks", nargs="+", choices=CHECKS)
    group.add_argument("--evidence-sha256", type=digest)
    group.add_argument("--interface-tested", type=nonnegative, help="独立预检通过题数")
    group.add_argument(
        "--formal-eligible", type=nonnegative, help="剔除预检和同族后的合格题数"
    )
    group.add_argument(
        "--episode-budget", type=nonnegative, help="已保留的正式执行次数"
    )
    args = parser.parse_args()
    if args.audit:
        print(json.dumps(audit(args), ensure_ascii=False, indent=2))
        return
    if any(
        value is not None
        for value in (
            args.checks,
            args.evidence_sha256,
            args.interface_tested,
            args.formal_eligible,
            args.episode_budget,
        )
    ):
        parser.error("声明选项仅可与 --audit 一起使用")
    if args.matrix or args.reserve:
        write_csv(sys.stdout, args.reserve)
        return
    count = sum(1 for _ in rows())
    report = {
        "mode": "preflight",
        "launches": 0,
        "planned_rows": count,
        "max_episodes": count * CAP * REPEATS,
        "required_checks": CHECKS,
        "interface_tasks_each": INTERFACE,
        "formal_cap_each": CAP,
        "repeats": REPEATS,
        "systems": {
            name: dict(role=s.role, admitted=False, blockers=[s.limitation])
            for name, s in SYSTEMS.items()
        },
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
