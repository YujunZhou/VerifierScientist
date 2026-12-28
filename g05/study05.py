"""The existing eight-GPU G04 queue with a separate immutable study manifest."""

from hashlib import sha256
from pathlib import Path

import acquire44
import judge04
import policy05
import prefix_probe as pp
import queue_g02 as files
import study44
import trial05
import validation as valid
from sources_g02 import check

FORMAT = "G05.1"
HERE = Path(__file__).resolve().parent
ALL_PHASES = ("screen", "static9", "static4")
DESIGN = ("screen",) if policy05.CALIBRATION == "diagnostic" else ALL_PHASES
FLAGS = set("fallback contact reached used pre eligible valid diff live missing provider direct_ok".split())
TEAM = {"tool", "delegate", "final", "invalid_action", "invalid_json", "absent"}
BILL = set(
    "size role prompt_tokens generated_tokens budget truncated removed matched last backend finish".split()
)
OUT_BITS = set("notice queued checked B WB limit cut lookup".split())
STATES = {"body", "old", "target", "state"}


def grid(rows, phase):
    check(phase in ALL_PHASES, "unknown G05 phase")
    first = phase == "screen"
    side = "A9" if first else "B" + phase[-1]
    tasks = ("PF03", "PD03") if first else ("PD03",)
    check(all(rows[k].split == "P" and rows[k].alias == k for k in tasks), "P inventory")
    return {f"{side}_{t}_{i}": (side, t, i, phase) for t in tasks for i in range(4 if first else 8)}


def inventory(phase):
    keys, v, rows, _ = study44.inventory("screen")
    study44.verify_manifest(HERE)
    jobs = grid(rows, phase)
    keys.update(
        format=FORMAT,
        scope=phase,
        grid=files.digest(jobs),
        wave_pack=keys["pack"],
        pack=sha256((HERE / "SHA256SUMS").read_bytes()).hexdigest(),
        structure=dict(
            blocks=len(jobs),
            terminal_slots=48 if phase == "screen" else 64,
            devices={"4": 6, "9": 2},
            calibration=policy05.CALIBRATION,
        ),
    )
    return keys, v, rows, jobs


def bits(z, keys):
    return all(valid.count(z[k]) and z[k] <= 1 for k in keys)


def _out(x):
    check(
        set(x) == OUT_BITS | STATES | {"extra", "item", "bad", "C", "Y", "harm"}
        and bits(x, OUT_BITS)
        and x["harm"]
        in ("none", "router_profile", "worker_profile", "liaison_search", "router_other", "worker_other")
        and x["B"] == int(x["harm"] != "none")
        and x["WB"] <= x["B"]
        and all(type(x[k]) is int and x[k] in (-1, 0, 1) for k in STATES)
        and all(valid.count(x[k]) for k in ("extra", "bad", "item"))
        and x["item"] <= 8
        and valid.number(x["C"])
        and x["C"] <= 1.000001
        and (x["Y"] is None or (valid.number(x["Y"]) and x["Y"] <= 1.000001)),
        "outcome",
    )
    if x["state"] == 1:
        check(
            x["item"] and x["target"] == x["body"] == x["checked"] == x["queued"] == 1, "unverified success"
        )


def validate(d, job, *, natural_sites=None):
    side, alias, i, phase = job
    natural = phase == "screen" or natural_sites is not None
    sites = ({"first", "after"} if alias == "PD03" else {"first"}) if natural else {"contact"}
    if natural_sites is not None:
        sites = natural_sites
    check(
        set(d) == {"cells", "calls", "repeat", "replay"}
        and set(d["cells"]) == sites
        and bits(d, ("repeat", "replay"))
        and d["repeat"] == int(i == 0)
        and d["replay"],
        "block fields",
    )
    for k, z in d["cells"].items():
        check(
            set(z) == FLAGS | {"arms", "kinds"}
            and bits(z, FLAGS)
            and len(z["kinds"]) == 2
            and all(t in TEAM for t in z["kinds"])
            and z["eligible"] == z["used"] * z["valid"] * (1 - z["pre"])
            and z["used"] <= z["reached"]
            and z["pre"] <= z["reached"]
            and z["live"] + z["missing"] <= z["contact"]
            and z["provider"] + z["missing"] <= z["contact"]
            and (z["reached"] or k != "first"),
            "reachability",
        )
        if natural:
            check(z["used"] == z["reached"] and not z["direct_ok"], "natural sample")
        else:
            check(
                z["eligible"] == z["live"]
                and z["reached"] == z["contact"]
                and z["used"] + z["missing"] == z["contact"]
                and z["direct_ok"] <= z["used"],
                "contact cell",
            )
        arms = z["arms"]
        check(set(arms) == ({"raw", "other"} if natural else set(policy05.ARMS)), "treatments")
        for ends in arms.values():
            check(type(ends) is list and len(ends) == 2, "tail count")
            for x in ends:
                _out(x)
                if not z["used"]:
                    check(x == arms["raw"][0], "changed fallback")
        if not natural and not z["direct_ok"]:
            check(arms["raw"] == arms["direct"], "edit fallback")
    c = d["calls"]
    check(type(c) is list and c, "physical samples")
    for item in c:
        check(
            set(item) == BILL
            and item["role"] in ("worker", "router", "edit")
            and item["size"] == ("4" if item["role"] == "worker" else side[1]),
            "physical routing",
        )
        acquire44._check_tokens(item, 96 if item["role"] == "edit" else 2048)
    check(
        sum(x["role"] == "edit" for x in c) == (0 if natural else d["cells"]["contact"]["used"]),
        "shared edit count",
    )
    return {size: judge04._usage([r for r in c if r["size"] == size]) for size in "49"}


def execute(v, meters, rows, job):
    d = trial05.execute(v, meters, rows, job)
    validate(d, job)
    return d


def check_block(b, p, rows, name, job):
    check(
        set(b) == {"name", "batch", "owner", "usage", "cost", "seconds", "data"}
        and b["name"] == name
        and b["batch"] == p["batch"]
        and valid.number(b["seconds"])
        and name == "_".join(map(str, job[:3]))
        and rows[job[1]].alias == job[1],
        "block identity",
    )
    expected = validate(b["data"], job)
    check(b["cost"] == expected and b["usage"] == pp.totals(expected.values()), "billing")
