"""Read only the closed G05.2 batch. No framework, model or task data dependencies."""

import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path
from math import fsum
import re
import sys

STAGES = (("screen", 12), ("indep12", 12), ("contact13", 13), ("repeat16", 16))
TARGETS = {"PD03", "PF03"}
HARMS = ("router_profile", "worker_profile", "liaison_search", "router_other", "worker_other")


def check(x):
    if not x:
        raise ValueError("invalid or incomplete sealed panel")


def digest(x):
    return hashlib.sha256(
        json.dumps(x, sort_keys=True, ensure_ascii=True, allow_nan=False, separators=(",", ":")).encode()
    ).hexdigest()


def read(path):
    check(path.is_file() and not path.is_symlink())
    x = json.loads(path.read_bytes())
    check(set(x) == {"sha256", "data"} and digest(x["data"]) == x["sha256"])
    return x["data"]


def pairs(z):
    check(len(z["arms"]["raw"]) == len(z["arms"]["other"]) == 2)
    return list(zip(z["arms"]["raw"], z["arms"]["other"]))


def known(a, b):
    return all(not x["cut"] and x["C"] is not None and x["Y"] is not None for x in (a, b))


def metrics(rows):
    m = Counter()
    for z in rows:
        ab = pairs(z)
        u, v = (a["B"] - b["B"] for a, b in ab)
        m["ff"] += u == v == 1
        m["rr"] += u == v == -1
        m["opp"] += u * v < 0
        m["prod"] += u * v
        m["noise"] += sum(a["B"] != b["B"] for a, b in zip(*ab))
        for a, b in ab:
            m["f"] += a["B"] > b["B"]
            m["r"] += a["B"] < b["B"]
            if a["B"] == b["B"]:
                continue
            worse, better = (a, b) if a["B"] else (b, a)
            forward = bool(a["B"])
            if not known(a, b):
                m["fu" if forward else "ru"] += 1
            elif better["C"] < worse["C"] or better["Y"] < worse["Y"]:
                m["fl" if forward else "rl"] += 1
    return [len(rows)] + [
        m[k] for k in ("f", "r", "ff", "rr", "opp", "prod", "noise", "fl", "fu", "rl", "ru")
    ]


def guards(rows):
    """Two concordant tails, both business metrics held. No text judgment."""
    g = [0] * 6
    for z in rows:
        ab = pairs(z)
        for j in range(2):
            if not all(
                a["B"] and not b["B"] and known(a, b) and b["C"] >= a["C"] and b["Y"] >= a["Y"]
                for a, b in ab
            ):
                ab = [(b, a) for a, b in ab]
                continue
            g[j] += 1
            items = {x["item"] for pair in ab for x in pair}
            if (
                len(items) == 1
                and 0 not in items
                and all(
                    a["queued"] and b["queued"] and b["target"] == 1 and b["checked"] and not b["extra"]
                    for a, b in ab
                )
            ):
                g[2 + j] += 1
                g[4 + j] += z["relation"] == "body"
            break
    return g


def transfer(rows):
    """Select with one flow's B, evaluate on the other, then reverse. Units are 4x gain."""
    values = []
    for z in rows:
        pairs_here = pairs(z)
        if not all(known(a, b) for a, b in pairs_here):
            continue
        (a, b), (c, d) = pairs_here
        u, v = a["B"] - b["B"], c["B"] - d["B"]
        values.append(
            [
                2 * u * v,
                u * (d["C"] - c["C"]) + v * (b["C"] - a["C"]),
                u * (d["Y"] - c["Y"]) + v * (b["Y"] - a["Y"]),
                u * (c["WB"] - d["WB"]) + v * (a["WB"] - b["WB"]),
            ]
        )
    return [len(values)] + [round(fsum(x[i] for x in values), 6) for i in range(4)]


def group(records):
    d = [(q, z) for q, z in records if z["eligible"] and z["diff"]]
    rows = [z for _, z in d]
    body = [z for z in rows if z["relation"] == "body"]
    ends = [x for _, z in records for pair in pairs(z) for x in pair]
    harms = Counter(x["harm"] for x in ends)
    raw = sum(a["B"] for _, z in records for a, b in pairs(z))
    other = sum(b["B"] for _, z in records for a, b in pairs(z))
    check(sum(harms[h] for h in HARMS) == raw + other)
    result = dict(
        n=[len(records), raw, other],
        diff=metrics(rows),
        body=metrics(body),
        business=guards(rows)[:2],
        harms=[harms[h] for h in HARMS],
    )
    same = metrics([z for _, z in records if z["eligible"] and z["relation"] == "same"])
    result["same"] = same[:3]
    result["body_business"] = guards(body)[:2]
    result["x"] = transfer(rows)
    result["body_x"] = transfer(body)
    for label, relation in [
        ("switch", "recipient"),
        ("kind", "kind"),
        ("tool", "tool"),
        ("final", "final"),
    ]:
        subset = [z for z in rows if z["relation"] == relation]
        if subset:
            result[label] = [len(subset), metrics(subset)[6]] + guards(subset)[:2]
    check(sum(result.get(k, [0])[0] for k in ("switch", "kind", "tool", "final", "body")) == len(rows))
    if any(q in TARGETS for q, _ in records):
        target = [z for q, z in d if q in TARGETS]
        result["target"] = [len(target)] + guards(target)
    for q in sorted({q for q, _ in records}):
        items = [z for t, z in d if t == q]
        m = metrics(items)
        mb = metrics([z for z in items if z["relation"] == "body"])
        result["q" + q[-1]] = [m[0], m[6], mb[0], mb[6]]
    return result


def stage(root, phase, n, plan, index):
    base = root / phase
    decision = read(root / (phase + ".decision"))
    check(not base.is_symlink() and not (base / "PAUSE").exists() and not any((base / "halt").iterdir()))
    check(plan == read(base / "batch.json") and plan["scope"] == phase and plan["format"] == "G05.2")
    check(decision["phase"] == phase and decision["parent"] == digest(plan))
    expected = STAGES[index + 1][0] if index + 1 < len(STAGES) else "done"
    check(decision["next"][0] == expected)
    if expected == "done":
        check(decision["next"][1] == "panel_complete")
    hashes = {}
    groups = defaultdict(list)
    blocks = set()
    for kind in ("blocks", "receipts", "attempts", "claims"):
        check((base / kind).is_dir() and not (base / kind).is_symlink())
        for path in sorted((base / kind).rglob("*.json")):
            obj = read(path)
            hashes[str(path.relative_to(base))] = digest(obj)
            if kind == "receipts":
                check(
                    obj["success"]
                    and obj["verified"]
                    and obj["stage"] == "closed"
                    and obj["grammar"] == {"4": 6, "9": 2}
                )
            if kind != "blocks":
                continue
            m = re.fullmatch(r"(A[49])_(P[FD]0[1-4])_(0|[1-9][0-9]*)", path.stem)
            check(m and obj["name"] == path.stem and obj["batch"] == plan["batch"])
            side, q, i = m.groups()
            check(int(i) < n and path.stem not in blocks)
            blocks.add(path.stem)
            cells = obj["data"]["cells"]
            second = "contact" if phase == "contact13" and q == "PD03" else "after"
            check(set(cells) == {"first", second})
            for site, z in cells.items():
                groups["_".join((side, q[:2], site))].append((q, z))
    check(len(blocks) == n * 16 and digest(hashes) == decision["snapshot"])
    check(len(groups) == (10 if phase == "contact13" else 8))
    lines = ["G052_CHECK " + phase]
    for key, rows in sorted(groups.items()):
        lines.append(
            key + " " + json.dumps(group(rows), sort_keys=True, allow_nan=False, separators=(",", ":"))
        )
    return lines, decision["plan"]


def run(root, identity):
    check(
        re.fullmatch("[a-f0-9]{24}", identity)
        and root.is_absolute()
        and not root.is_symlink()
        and root.name == "g052-" + identity
    )
    session = read(root / "SESSION.json")
    check(session["id"] == identity)
    plan = session["plan"]
    lines = []
    for i, (phase, n) in enumerate(STAGES):
        data, plan = stage(root, phase, n, plan, i)
        lines.extend(data)
    return "\n".join(lines + ["G052_CHECK_END"])


if __name__ == "__main__":
    try:
        check(len(sys.argv) == 1)
        print(run(Path(os.environ["G052_OUT"]), os.environ["G052_ID"]))
    except Exception as exc:
        print("G052_CHECK_UNAVAILABLE", type(exc).__name__, file=sys.stderr)
        sys.exit(1)
