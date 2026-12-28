"""G05.2: launch only natural-action measurements on the eight Train-R P aliases."""

from hashlib import sha256
from pathlib import Path
import statistics

import policy_n
import policy05
import prefix_probe as pp
import queue_g02 as files
import study05
import study44
import trial_n
import validation as valid
from sources_g02 import check

HERE = Path(__file__).resolve().parent
FORMAT = "G05.2"
DESIGN = ("screen",)
BARRIER_SECONDS = policy_n.TARGET + 3600
TARGETS = {"PF03", "PD03"}


def second(alias, phase):
    if phase.startswith("deleg"):
        return "delegate"
    if phase.startswith("contact") and alias == "PD03":
        return "contact"
    return "after"


def grid(rows, phase):
    check(policy05.CALIBRATION == "diagnostic", "calibration lock")
    n = policy_n.units(phase)
    aliases = sorted(k for k, r in rows.items() if r.split == "P")
    check(set(aliases) == trial_n.PANEL and len({rows[k].family for k in aliases}) == 8, "P families")
    for k in aliases:
        check(
            rows[k].alias == k and rows[k].domain == ("finance" if k[1] == "F" else "daily_life"), "scope"
        )
    return {f"{s}_{k}_{i}": (s, k, i, phase) for i in range(n) for k in aliases for s in ("A4", "A9")}


def inventory(phase):
    keys, v, rows, _ = study05.inventory("screen")
    # Do not install even the public or business projections of any T task.
    rows = {k: r for k, r in rows.items() if r.split == "P"}
    check(sum(r.c7 for r in rows.values()) == sum(r.counter for r in rows.values()) == 1, "missing anchors")
    study44.verify_manifest(HERE)
    jobs = grid(rows, phase)
    keys.update(
        format=FORMAT,
        scope=phase,
        grid=files.digest(jobs),
        g05_pack=keys["pack"],
        pack=sha256((HERE / "SHA256SUMS").read_bytes()).hexdigest(),
        structure=dict(
            blocks=len(jobs),
            terminal_slots=8 * len(jobs),
            units=policy_n.units(phase),
            devices={"4": 6, "9": 2},
            calibration=policy05.CALIBRATION,
            target_hours=policy_n.TARGET // 3600,
            max_phases=4,
        ),
    )
    return keys, v, rows, jobs


def validate(d, job):
    side, alias, i, phase = job
    check(
        alias in trial_n.PANEL
        and side in ("A4", "A9")
        and type(i) is int
        and 0 <= i < policy_n.units(phase),
        "grid",
    )
    sites = {"first", second(alias, phase)}
    check(set(d["cells"]) == sites, "night cut points")
    clean = {}
    for site, z in d["cells"].items():
        relation = z["relation"]
        check(
            study05.bits(z, ("delegable", "liaison"))
            and valid.count(z["saved_calls"])
            and (not z["liaison"] or alias == "PD03" and z["contact"])
            and (not z["saved_calls"] or not phase.startswith("indep") and not z["diff"] and z["reached"]),
            "anchor diagnostics",
        )
        a, b = z["kinds"]
        if not z["used"]:
            check(
                a == b == "absent" and not z["valid"] and not z["diff"] and relation == "absent", "absent"
            )
        elif not z["valid"]:
            check(relation == "invalid", "invalid")
        elif not z["diff"]:
            check(a == b and relation == "same", "same")
        elif a != b:
            check(relation == "kind", "kind")
        elif a == "delegate":
            check(relation in ("body", "recipient"), "delegation")
        else:
            check(a in ("final", "tool") and relation == a, "non-delegation")
        check(not z["fallback"] or site == "after" and not z["used"], "fallback")
        check(
            alias == "PD03" or not any(z[k] for k in ("live", "provider", "contact", "missing")),
            "PD03 only",
        )
        arms = {}
        for name, ends in z["arms"].items():
            arms[name] = []
            for x in ends:
                check(valid.count(x["writes"]), "writes")
                if alias not in TARGETS:
                    check(
                        all(x[k] == -1 for k in study05.STATES)
                        and all(
                            x[k] == 0 for k in ("queued", "checked", "item", "extra", "notice", "lookup")
                        ),
                        "no content assessment",
                    )
                arms[name].append({k: v for k, v in x.items() if k != "writes"})
                if not z["used"]:
                    check(x == z["arms"]["raw"][0], "shared anchor")
        clean[site] = dict(
            {k: v for k, v in z.items() if k not in {"relation", "delegable", "liaison", "saved_calls"}},
            arms=arms,
        )
    return study05.validate(dict(d, cells=clean), job, natural_sites=sites)


def execute(v, meters, rows, job):
    result = trial_n.execute(v, meters, rows, job)
    validate(result, job)
    return result


def check_block(b, p, rows, name, job):
    check(
        set(b) == {"name", "batch", "owner", "usage", "cost", "seconds", "data"}
        and p["format"] == FORMAT
        and p["scope"] == job[3]
        and b["batch"] == p["batch"]
        and b["name"] == name == "_".join(map(str, job[:3]))
        and valid.number(b["seconds"])
        and rows[job[1]].alias == job[1]
        and rows[job[1]].split == "P",
        "night block",
    )
    cost = validate(b["data"], job)
    check(b["cost"] == cost and b["usage"] == pp.totals(cost.values()), "billing")


def phase_evidence(base, plan, meta, records):
    # Use only sealed clock readings. finish must reproduce the decision even days later.
    receipts = [files.read(f) for f in sorted((base / "receipts").glob("*.json"))]
    origin = files.read(base.parent / "SESSION.json")["plan"]["created"]
    check(
        len(receipts) == meta["attempts"] > 0 and len(records) == 2 * plan["structure"]["blocks"],
        "phase size",
    )
    check(
        all(r["seconds"] >= 0 and abs(r["gpu_hours"] - 8 * r["seconds"] / 3600) < 1e-6 for r in receipts),
        "node clock",
    )
    end = max(r["start"] + r["seconds"] for r in receipts)
    start = plan["created"]
    # First acquisition per node estimates the fixed cost independent of staggered starts.
    claims = {}
    for path in sorted((base / "claims").glob("*/owner.json")):
        c = files.read(path)
        claims[c["owner"]] = min(c["start"], claims.get(c["owner"], float("inf")))
    startup = [max(0, claims[r["owner"]] - r["start"]) for r in receipts if r["owner"] in claims]
    check(startup and end >= start - 60 and start >= origin - 60, "node clocks")
    duration = max(1, round(end - start))
    return dict(
        policy_n.evidence(records),
        calls=sum(
            len(b["data"]["calls"]) for b in (files.read(f) for f in (base / "blocks").glob("*.json"))
        ),
        duration=duration,
        elapsed=max(duration, round(end - origin)),
        setup=min(duration - 1, round(statistics.median(startup))),
        units=plan["structure"]["units"],
        nodes=plan["nodes"],
        active=len(receipts),
    )
