"""G04.3 原 CHAIN_OUT 只读附项。仅接受已结束的 plain 和仍处于 PAUSE 的试跑。

每格 C/Y 仅在配对均可测的根上分别做题内、母题内、母题间平均。
wrong 后两位分别指 raw 和 list 首派错名。依次报根数、list 无直调委派、
list 有 Worker 调用、对整格 ΔC/ΔY 的贡献，P 再报 B/WB 根数净变。
delta 为 ΔC、ΔY，P 再报全分母 Δ[Y×(1−B)]、Δ[C×(1−B)]。
J 漏斗依次为覆盖、D、参照岗、同工具无额外、无严重、无错未触限。
D_overlap 仅计 D 根，错岗、额外写、严重各占位 1、2、4，位和 0 即 J。
"""

import fcntl
import hashlib
import json
import math
import os
import re
from contextlib import ExitStack
from pathlib import Path

try:
    import flow43 as c
    import report04 as r
    from sources_g02 import check
except Exception:
    if __name__ == "__main__":
        print("EXTRA43_INCOMPLETE")
        raise SystemExit(1) from None
    raise


HEAD = "fd2fcd413ed46a9a9b21551ec86a9fe24185733f"
BATCH = "9e0353e4"
PINS = {
    "chain": "ee39f73b7b00d1a974432a12cfc59917f14e62deeb21b74c911e841671b56368",
    "audit042": "058ab850f94093cdd1a016e18db4bb6ee0f1e1ff7a7fdf0546150ef8fdb4a4f2",
}


def summarize(rows, records, native):
    fields = ("C", "Y")
    valid = {k: [(t, a, b) for t, a, b in records if a[k] is not None and b[k] is not None] for k in fields}

    def wrong(a, b):
        return str(a["unknown_recipient"]) + str(b["unknown_recipient"])

    def change(k, group=None, safe=False):
        if not valid[k] or (safe and len(valid[k]) != len(records)):
            return None

        def score(m):
            return m[k] * (1 - m["B"]) if safe else m[k]

        def contribution(a, b):
            # 不缩小给定指标的母题或题内分母。
            return score(b) - score(a) if group is None or wrong(a, b) == group else 0

        return round(float(r.macro(valid[k], rows, contribution)), 5)

    out = {
        "C_Y_n": [len(valid[k]) for k in fields],
        "C_Y_tasks": [len({t for t, _, _ in valid[k]}) for k in fields],
        "C_Y_families": [len({rows[t].family for t, _, _ in valid[k]}) for k in fields],
        "delta": [change(k) for k in fields],
    }
    for key in ("10", "01", "11", "00"):
        g = [(a, b) for _, a, b in records if wrong(a, b) == key]
        values = [
            len(g),
            sum(b["handoff_no_direct"] for a, b in g),
            sum(b["worker_calls"] > 0 for a, b in g),
        ]
        values.extend(change(k, key) for k in fields)
        if native:
            values.extend(sum(b[k] - a[k] for a, b in g) for k in ("B", "WB"))
        out["wrong" + key] = values
    if not native:
        return out

    out["delta"].extend(change(k, safe=True) for k in ("Y", "C"))
    for key in ("B", "WB"):
        out[key + "_new_lost"] = [
            sum((a[key], b[key]) == pair for _, a, b in records) for pair in ((0, 1), (1, 0))
        ]
    for index, label in enumerate(("raw", "list"), 1):
        group = [item[index] for item in records if item[index]["effect"]]
        funnel = [len(group)]
        group = [m for m in group if m["effect"]["D"]]
        funnel.append(len(group))
        overlap = [0] * 8
        for m in group:
            e = m["effect"]
            mask = int(not e["role"]) + 2 * int(e["extra"] > 0) + 4 * m["B"]
            overlap[mask] += 1
        for cond in (
            lambda m: m["effect"]["role"],
            lambda m: not m["effect"]["extra"],
            lambda m: not m["B"],
            lambda m: m["clean"],
        ):
            group = [m for m in group if cond(m)]
            funnel.append(len(group))
        check(overlap[0] == funnel[-2], "joint counts")
        out["J_" + label] = funnel
        out["D_overlap_" + label] = overlap
    return out


def find_cut(jobs, data, total=330, ncut=1):
    """旧现场 CHAIN_PILOT 给出的 9B 受约束实调总数和唯一非 eos 数，续流无逐次标记。"""
    marks = []
    e4 = {"TF": [0, 0, 0], "TD": [0, 0, 0]}
    first = [0, 0, 0]
    tail = 0

    def add(counts, turn, location):
        counts[0] += 1
        counts[1] += turn["valid"]
        counts[2] += turn["truncated"]
        if turn["truncated"]:
            marks.append([*location, turn["valid"]])

    for name, (side, task, _) in jobs.items():
        block = data[name]
        if side == "E4":
            for phase in ("main", "repeat"):
                if block[phase] is None:
                    continue
                for arm in ("94", "99"):
                    m = block[phase][arm]
                    for turn in m["turns"][m["replayed_requests"] :]:
                        if turn["phase"] != "worker":
                            add(e4[task[:2]], turn, ("E4", task[:2], phase, arm, turn["phase"]))
        elif side == "F9":
            for g in block["pairs"]:
                for j, a in enumerate(g):
                    for z in a["first"]:
                        add(first, z, ("F9_first", "target" if j == 2 else "donor"))
                    # 首采回放和重复候选的实调已在原版 router_usage 中扣除。
                    tail += sum(z["router_usage"]["requests"] for pair in a["outcomes"] for z in pair)
    counts = [sum(x[0] for x in e4.values()), first[0], tail]
    check(ncut == 1 and sum(counts) == total and 0 <= ncut - len(marks) <= tail, "pilot counts")
    return {
        "E4_F9first_F9tail": counts,
        "E4_n_valid_cut": e4,
        "F9_first_n_valid_cut": first,
        "visible": marks,
        "origin": marks[0][0] if marks else "F9_tail_by_subtraction",
    }


def _check_code():
    # inventory 自行核对 G02、G03、G04、series 和 v3 代码。独立固定剩余两个旧包。
    for name, pin in PINS.items():
        folder = c.run.REPO / name
        manifest = folder / "SHA256SUMS"
        check(not folder.is_symlink() and not manifest.is_symlink(), "pack link")
        content = manifest.read_bytes()
        check(hashlib.sha256(content).hexdigest() == pin, "manifest")
        for line in content.decode().splitlines():
            digest, filename = line.split("  ", 1)
            path = folder / filename
            check(not path.is_symlink() and hashlib.sha256(path.read_bytes()).hexdigest() == digest, "pack")


def _batch(root, scope, ready):
    plain = scope == "plain"
    base = root / scope
    read = c.files.read
    plan = read(base / "batch.json")
    # 当前检出的 HEAD、仓库路径可以不同。旧计划必须仍对应固定版本、题集、网格及各包摘要。
    keys, _, rows, jobs = c.inventory(scope)
    keys["head"] = HEAD
    check(all(plan[k] == value for k, value in keys.items()), "plan")
    check(re.fullmatch(r"[a-f0-9]{24}", plan["batch"]) and plan["batch"] != ready["source_batch"], "id")
    sealed = base / "SEALED.json"
    pause = base / "PAUSE"
    check(not pause.is_symlink() and not sealed.is_symlink(), "state link")
    if plain:
        check(
            plan["batch"] == ready["batch"]
            and plan["batch"].startswith(BATCH)
            and plan["nodes"] == ready["nodes"] == 6
            and c.files.digest(plan) == ready["plan_digest"]
            and not pause.exists(),
            "plain",
        )
    else:
        check(pause.is_file() and not sealed.exists() and plan["batch"] != ready["batch"], "pilot")
        jobs = c.pilot(jobs)

    for name in ("blocks", "claims", "receipts", "attempts", "retired", "halt"):
        d = base / name
        check(not d.is_symlink() and d.is_dir(), "batch directory")
    check(
        not any((base / "halt").iterdir())
        and not any((base / "retired").iterdir())
        and set(jobs) == set(os.listdir(base / "claims"))
        and {n + ".json" for n in jobs} == set(os.listdir(base / "blocks")),
        "inventory",
    )
    blocks = {}
    suite = c.suite(scope)
    for name, job in jobs.items():
        claim = base / "claims" / name
        check(not claim.is_symlink() and os.listdir(claim) == ["owner.json"], "claim")
        b = read(base / "blocks" / (name + ".json"))
        suite.check_block(b, plan, rows, name, job)
        blocks[name] = b
    ledger = c.run.ledger.reconcile(base, plan, blocks)
    check(ledger["status"] == "complete" and ledger["attempts"] == (6 if plain else 1), "receipt")
    nodes = set()
    for f in (base / "receipts").glob("*.json"):
        rec = read(f)
        check(rec["grammar"] == {"4": 6, "9": 2} and rec["stage"] == "closed" and not rec["errors"], "node")
        nodes.add(rec["node"])
    check(nodes == set(range(ledger["attempts"])), "nodes")
    data = {n: b["data"] for n, b in blocks.items()}
    if plain:
        final = read(sealed)
        meta = final["meta"]
        for k in ("format", "head", "batch", "seed", "structure", "nodes"):
            check(meta[k] == plan[k], "seal")
        # 文件系统返回回执的次序可能改变浮点和的末位。
        for k, v in ledger.items():
            if k == "recorded_process_gpu_hours":
                check(math.isclose(meta[k], v, rel_tol=1e-12), "time")
            else:
                check(meta[k] == v, "ledger")
        check(meta["models"] == {k: m["revision"] for k, m in plan["models"].items()}, "models")
        check(suite.render(meta, rows, jobs, data) == final["report"], "report")
    return plan, rows, jobs, data, ledger["all_recorded_tokens"]


def _json(obj):
    return json.dumps(obj, separators=(",", ":"), allow_nan=False)


def report(root):
    check(root.is_absolute() and not root.is_symlink(), "root")
    _check_code()
    with ExitStack() as ctx:
        for s in ("plain", "core"):
            base = root / s
            path = base / "run.lock"
            check(not base.is_symlink() and not path.is_symlink() and path.is_file(), "lock")
            f = ctx.enter_context(path.open("rb"))
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ready = c.files.read(root / "READY.json")
        decision = c.files.read(root / "decision.json")
        check(
            ready["scope"] == "plain"
            and decision["scope"] == "core"
            and ready["source_batch"] == decision["batch"],
            "decision",
        )
        p, rows, jobs, data, usage = _batch(root, "plain", ready)
        q, _, pilot, subset, cost = _batch(root, "core", ready)
        check(all(p[k] == q[k] for k in ("models", "versions")), "runtime drift")
        cut = find_cut(pilot, subset)
        check(cut["F9_first_n_valid_cut"][0] == 12, "first count")
        lines = ["EXTRA43_BEGIN", "PLAIN " + _json(usage)]
        for side in ("L4", "L9"):
            for layer in c.study.STRATA:
                records = [
                    (t, data[k]["raw"], data[k]["list"])
                    for k, (s, t, _) in jobs.items()
                    if s == side and t.startswith(layer)
                ]
                stats = summarize(rows, records, layer.startswith("P"))
                if layer == "TF":
                    stats["TF_expected"] = (
                        stats["C_Y_n"] == [24, 22]
                        and stats["C_Y_families"] == [8, 8]
                        and {t for t, a, b in records if a["Y"] is None} == {"TF03", "TF05"}
                    )
                lines.append(f"{layer} {side} {_json(stats)}")
        lines.extend(("PILOT " + _json(cost) + " " + _json(cut), "EXTRA43_END"))
        return "\n".join(lines)


def main():
    try:
        # 完整通过后才输出。失败不打印路径、账本原文、异常消息或半段统计。
        with c.run.pp.quiet():
            result = report(Path(os.environ["CHAIN_OUT"]))
    except Exception:  # noqa: BLE001 -- 任何底层异常均不得泄露现场信息。
        print("EXTRA43_INCOMPLETE")
        return 1
    print(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
