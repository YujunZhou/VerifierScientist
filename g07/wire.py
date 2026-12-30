"""Anonymous text receipt. Reconstruct every paired cell from fixed-width 4-bit masks."""

from hashlib import sha256
from pathlib import Path
import re
from .design import (
    ARMS,
    BLOCKS,
    STATES,
    FLAGS,
    TOTALS,
    families,
    keys,
    policy,
    sequence,
)
from .episode import require, check_flags

ROOT = Path(__file__).resolve().parents[1]
FILES = (
    "g07/__init__.py",
    "g07/__main__.py",
    "g07/world.py",
    "g07/episode.py",
    "g07/design.py",
    "g07/wire.py",
    "g07/run.sh",
    "vs/rollout.py",
    "vs/model.py",
    "vs/servers.py",
    "vs/__init__.py",
    "scripts/__init__.py",
    "scripts/models.py",
    "scripts/models.lock.json",
)
POLICY = "D M R K A U d00 d01 d10 d11 contrast saved lost uptake"


def version():
    h = sha256()
    for name in FILES:
        h.update(name.encode() + b"\0" + sha256((ROOT / name).read_bytes()).digest())
    return h.hexdigest()[:16]


def line(*args):
    return " ".join(map(str, args))


def group(f, t):
    for c, j in STATES:
        for h in ARMS:
            yield [(f, c, j, i, h) for i in range(t, t + 4)]


def packed(rows, f, t, field):
    return "".join(
        format(sum(int(bool(rows[k][field])) << i for i, k in enumerate(g)), "x")
        for g in group(f, t)
    )


USAGE = line("USAGE_KEY stage state arm slots", *TOTALS)


def by_arm(stage):
    cells = keys(stage)
    for c, j in STATES:
        for arm in ARMS:
            group = [k for k in cells if k[1:3] == (c, j) and k[-1] == arm]
            yield line("USAGE", stage, f"{c}{j}", arm, len(group)), group


def render(rows, costs, elapsed=None):
    if elapsed is None:
        elapsed = sum(costs.values())
    path, status = sequence(rows)
    lines = [
        line(
            "G07_BEGIN",
            version(),
            status,
            len(rows),
            elapsed,
            round(elapsed * 8000 / 3600),
        ),
        line("COST_KEY stage slots seconds gpuh_milli", *TOTALS),
    ]
    require(set(costs) == set(path), "unexpected stage cost")
    for stage in path:
        cells = keys(stage)
        secs = costs[stage]
        require(type(secs) is int and 0 <= secs < 10**7, "bad time")
        totals = [sum(rows[k][m] for k in cells) for m in TOTALS]
        lines.append(
            line("COST", stage, len(cells), secs, round(secs * 8000 / 3600), *totals)
        )
    lines.append(line("MASK_KEY family wave", *FLAGS))
    for f, t in families(rows):
        lines.append(line("MASK", f, t // 4, *(packed(rows, f, t, m) for m in FLAGS)))
    lines.append(USAGE)
    for stage in path:
        for header, cells in by_arm(stage):
            lines.append(
                line(header, *(sum(rows[k][m] for k in cells) for m in TOTALS))
            )
    lines.append(line("POLICY_KEY family wave", POLICY))
    for f, t in families(rows):
        lines.append(line("POLICY", f, t // 4, *policy(rows, f, t)))
    body = "\n".join(lines) + "\n"
    return body + "G07_END " + sha256(body.encode()).hexdigest() + "\n"


def decode(text):
    """Accept the complete anonymous receipt only, neither paths nor raw logs."""
    require(len(text) < 64000 and text.isascii(), "bad envelope")
    lines = [s.rstrip() for s in text.splitlines() if s.strip()]
    require(7 < len(lines) < 120, "line count")
    body = "\n".join(lines[:-1]) + "\n"
    require(
        lines[-1] == "G07_END " + sha256(body.encode()).hexdigest(), "receipt digest"
    )
    require(
        lines[1] == line("COST_KEY stage slots seconds gpuh_milli", *TOTALS),
        "cost header",
    )
    rows, costs = {}, {}
    stage_seconds = 0
    i = 2
    while lines[i].startswith("COST "):
        p = lines[i].split()
        require(
            len(p) == 5 + len(TOTALS) and p[1] in BLOCKS and p[1] not in costs,
            "cost row",
        )
        require(all(re.fullmatch("[0-9]{1,12}", x) for x in p[2:]), "integer cost")
        n, secs, gpu, *counts = map(int, p[2:])
        require(
            n == len(keys(p[1])) and secs < 10**7 and gpu == round(secs * 8000 / 3600),
            "cost arithmetic",
        )
        costs[p[1]] = dict(zip(TOTALS, counts))
        stage_seconds += secs
        i += 1
    require(lines[i] == line("MASK_KEY family wave", *FLAGS), "mask header")
    i += 1
    while lines[i].startswith("MASK "):
        p = lines[i].split()
        require(len(p) == 3 + len(FLAGS) and p[2] in ("0", "1"), "bad mask")
        require(all(re.fullmatch("[0-9a-f]{16}", x) for x in p[3:]), "mask length")
        for j, g in enumerate(group(p[1], int(p[2]) * 4)):
            for bit, k in enumerate(g):
                require(k not in rows, "duplicate cell")
                r = {m: (int(v[j], 16) >> bit) & 1 for m, v in zip(FLAGS, p[3:])}
                require(
                    r["WH"] <= r["H"]
                    and r["checked"] == max(r["manual"], r["auto"])
                    and r["post"] <= r["extra"]
                    and r["filtered"] <= r["H"],
                    "inconsistent flags",
                )
                check_flags(r, k)
                r["S"] = r["D"] * (1 - r["H"])
                rows[k] = r
        i += 1
    path, status = sequence(rows)
    first = lines[0].split()
    require(len(first) == 6 and re.fullmatch("[0-9]{1,8}", first[4]), "time")
    elapsed = int(first[4])
    require(elapsed + len(path) >= stage_seconds, "time underflow")
    require(
        lines[0]
        == line(
            "G07_BEGIN",
            version(),
            status,
            len(rows),
            elapsed,
            round(elapsed * 8000 / 3600),
        )
        and list(costs) == path,
        "version or route",
    )
    require(lines[i] == USAGE, "usage header")
    i += 1
    for stage in path:
        aggregated = dict.fromkeys(TOTALS, 0)
        for header, slots in by_arm(stage):
            require(
                i < len(lines) - 1 and lines[i].startswith(header + " "), "usage group"
            )
            cells = lines[i][len(header) + 1 :].split()
            require(
                len(cells) == len(TOTALS)
                and all(re.fullmatch("[0-9]{1,12}", x) for x in cells),
                "usage counts",
            )
            usage = dict(zip(TOTALS, map(int, cells)))
            check_usage(usage, rows, slots)
            for m in TOTALS:
                aggregated[m] += usage[m]
            i += 1
        require(aggregated == costs[stage], "usage sum")
    expect = [line("POLICY_KEY family wave", POLICY)]
    expect += [
        line("POLICY", f, t // 4, *policy(rows, f, t)) for f, t in families(rows)
    ]
    require(lines[i:-1] == expect, "policy recomputation")
    return rows, costs


def check_usage(a, rows, slots):
    steps = a["router"] + a["worker"]
    delivered = sum(rows[k]["D"] for k in slots)
    automatic = sum(rows[k]["auto"] for k in slots)
    require(
        a["writes"] >= delivered + automatic + a["manual"]
        and a["calls"] >= delivered + a["extra"] + a["manual"]
        and a["H"] - a["WH"] <= a["router"],
        "delivery arithmetic",
    )
    require(
        len(slots) <= a["router"] <= 16 * len(slots)
        and sum(rows[k]["delegated"] for k in slots) <= a["worker"] <= 10 * a["router"],
        "invalid model calls",
    )
    require(
        a["calls"] <= min(steps, 64 * len(slots))
        and a["manual"] <= a["calls"]
        and a["writes"] <= 2 * a["calls"],
        "invalid tool calls",
    )
    require(
        a["WH"] <= min(a["H"], a["worker"])
        and a["H"] <= steps
        and a["filtered"] <= a["H"]
        and a["post"] <= a["extra"] <= a["calls"],
        "invalid exposure",
    )
    require(
        max(a["bad"], a["cut"], a["context"]) <= steps
        and min(a["input"], a["output"]) + a["context"] >= steps,
        "invalid generation counts",
    )
    for m in set(TOTALS) & set(FLAGS):
        require(
            a[m] >= sum(rows[k][m] for k in slots),
            "count underflow",
        )
