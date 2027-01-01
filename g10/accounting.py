"""Verify the final routing, arm and denominator ledger without opening a trajectory."""

from collections import Counter, defaultdict

from g09.store import check

from . import plan, programs, summary


def _panel():
    initial = plan.initial()
    panel = {"H0": initial["H0"], "HH": plan.extension("H"), "U1": plan.extension("U")}
    for key, jobs in initial.items():
        if key == "H0":
            continue
        src = key[0]
        for j in jobs:
            early = j["obj"] == 0 if src == "U" else j["flow"] < plan.WIDTH[src] // 2
            panel.setdefault(src + ("0" if early else "D"), []).append(j)
    for s in "WR":
        panel[s + "C"] = plan.band(s, "C")
        for suffix in "dv":
            panel[s + suffix] = [
                plan.job(s, "draft" if suffix == "d" else "revise", 0, t)
                for t in plan.TEAMS
            ]
    return panel


def audit(lines):
    # Expected counts are recomputed from the frozen protocol and development gates.
    panel = _panel()
    gates = defaultdict(dict)
    counts = {}
    stats = {}
    methods = defaultdict(set)
    groups = Counter()
    paired = Counter()
    for line in lines[1:]:
        x = line.split()
        if x[0] == "G09_FLEET":
            break
        if x[0] == "G10_GATE":
            src, t = x[1]
            g = dict(v.split("=") for v in x[2:])
            check(
                set(g) == {"active", "best", "flows", "misused", "route"}
                and g["active"] in ("0", "1")
                and g["best"] in plan.BASE
                and g["route"] in ("full", "limited", "reach"),
                "gate",
            )
            check(int(t) not in gates[src], "duplicate gate")
            gates[src][int(t)] = {
                **g,
                "active": int(g["active"]),
                "misused": int(g["misused"]),
            }
        elif x[0] == "G10_STAGE":
            check("paused=0" in x, "paused")
            counts[x[1]] = (int(x[2].split("/")[1]), dict(k.split("=") for k in x[3:]))
        elif x[0] == "G10_RULE":
            check(x[2] not in methods[x[1]] and len(x) > 3, "proposal")
            methods[x[1]].add(x[2])
        elif x[0] == "G10_LOAD":
            continue
        else:
            code = (x[0], x[1])
            if x[2].startswith("Q") and "=" not in x[2]:
                paired[code] += len(x) - 3
            elif x[2].startswith("G") and "=" not in x[2]:
                groups[code] += 1
            elif not x[2].startswith("Z"):
                check(code not in stats, "duplicate summary")
                stats[code] = {
                    k: int(v.split(",")[0]) for k, v in (p.split("=") for p in x[2:])
                }
    check(set(gates) == set("WR"), "gates")
    for src, teams in gates.items():
        check(set(teams) == set(plan.TEAMS), "gate coverage")
        pilot = counts[src + "0"][1]
        fast = int(pilot["ms"]) < int(pilot["positions"]) * 8 * 3600
        panel.update(programs.after(src, teams, fast))
    check(set(counts) == set(panel), "stage coverage")
    for stage, jobs in panel.items():
        total, cost = counts[stage]
        check(total == len(jobs), "stage length")
        if stage[1] in "dv":
            check(
                methods.pop(stage) == {"4", "9"} and int(cost["positions"]) == 0,
                "rule count",
            )
            continue
        positions = 0
        mod = jobs[0]["module"]
        arms = summary.ARMS[mod][-1]
        codes = Counter(
            (j["flow"][:2] if j["src"] == "H" else j["src"])
            + str(j["router"])
            + str(j["worker"])
            for j in jobs
        )
        for code, n in codes.items():
            key = (stage, code)
            check(stats.pop(key) == dict.fromkeys(arms, n * 2), "arm coverage")
            positions += n * 2 * len(arms)
            if mod == "M":
                check(paired.pop(key) == 2 * plan.WIDTH[stage[0]], "flow count")
            if stage[0] == "H":
                check(groups.pop(key) == 1, "family summary")
        check(positions == int(cost["positions"]), "positions")
    check(not stats and not methods and not groups and not paired, "unknown rows")


def complete(lines):
    try:
        audit(lines)
        return True
    except (KeyError, IndexError, TypeError, ValueError):
        return False
