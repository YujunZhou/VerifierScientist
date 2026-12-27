"""One scheduled pair, or a block of six private views kept in memory for G/H."""

import hashlib
from collections import Counter
from pathlib import Path

import acquire44 as ac
import launch
import prefix_probe as pp
import queue_g02 as files
import study
import validation
from sources_g02 import check

acquire_pair = ac.acquire
FORMAT = "G04.4"
HERE = Path(__file__).resolve().parent
BASIC = ("list", "enum")
GUIDE = ("guide", "scope")
MODES = BASIC + GUIDE
DESIGN = {
    "screen": (BASIC, (0,)),
    "guide": (GUIDE, (0,)),
    "timing": (("early", "late"), (0,)),
    "verify": (BASIC, (1,)),
    "verify_g": (GUIDE, (1,)),
    "repeat": (MODES, (1,)),
    "judge": (BASIC, (2, 3)),
    "judge_g": (MODES, (2, 3)),
}


def grid(rows, phase):
    modes, waves = DESIGN[phase]
    jobs = {}
    pairs = [(a, b) for a, b in study.couples(rows) if rows[a].split == "P"]
    check(len(pairs) == 4 and len({rows[t].family for pair in pairs for t in pair}) == 8, "P panel")
    for a, b in pairs:
        for side in ("F4", "F9"):
            for mode in modes:
                for wave in waves:
                    if phase.startswith("judge"):
                        jobs[f"{side}_{mode}_{wave}_{a}_{b}"] = (side, a + "_" + b, 0, mode, wave)
                    else:
                        for t in (a, b):
                            for i in range(3):
                                jobs[f"{side}_{mode}_{wave}_{t}_{i}"] = (side, t, i, mode, wave)
    return jobs


def verify_manifest(folder):
    listed = set()
    for line in (folder / "SHA256SUMS").read_text().splitlines():
        sha, name = line.split("  ", 1)
        path = folder / name
        check(
            path.name == name
            and not path.is_symlink()
            and hashlib.sha256(path.read_bytes()).hexdigest() == sha,
            "wave manifest",
        )
        listed.add(name)
    check({p.name for p in folder.glob("*.py")} <= listed, "unlisted code")


def inventory(phase):
    keys, v, rows, _ = launch.inventory("all")
    jobs = grid(rows, phase)
    for folder in (HERE, HERE.parent / "chain", HERE.parent / "audit042"):
        verify_manifest(folder)

    def pin(dirname):
        return hashlib.sha256((HERE.parent / dirname / "SHA256SUMS").read_bytes()).hexdigest()

    n = len(jobs) * (6 if phase.startswith("judge") else 1)
    structure = {
        "blocks": len(jobs),
        "pairs": n,
        "terminal_slots": 4 * n,
        "modules": dict(Counter(j[0] for j in jobs.values())),
        "devices": {"4": 6, "9": 2},
    }
    keys.update(
        format=FORMAT,
        scope=phase,
        series_pack=keys["pack"],
        chain_pack=pin("chain"),
        audit_pack=pin("audit042"),
        pack=pin("wave"),
        grid=files.digest(jobs),
        structure=structure,
    )
    return keys, v, rows, jobs


def execute(v, meters, rows, job):
    side, t, i, mode, wave = job
    if "_" not in t:
        d, _, x = acquire_pair(v, meters, rows[t], i, side, mode, wave)
        return {"pair": d, "extra": x}
    # Only public actions and evidence enter study.paired. No terminal metadata in a view.
    extras = [[], []]
    judges = {s: ac.Judge(m, s) for s, m in meters.items()}

    def acquire(v, unused, row, index, side):
        d, view, x = acquire_pair(v, meters, row, index % 10, side, mode, wave)
        extras[t.split("_").index(row.alias)].append(x)
        return d, view

    base = 44000 + wave * 100 + sorted(a for a, r in rows.items() if r.split == "P").index(t.split("_")[0])
    output = study.paired(v, judges, rows, t, base, side, acquire)
    return dict(output, extras=extras, judges={s: m.calls for s, m in judges.items()})


def validate(data, rows, job):
    side, t, i, mode, wave = job
    if "_" not in t:
        check(set(data) == {"pair", "extra"}, "pair keys")
        return ac.validate(data["pair"], data["extra"], rows[t], i, side, mode, wave)
    check(
        set(data) == {"pairs", "links", "fixed", "extras", "judges"}
        and set(data["judges"]) == set(study.SIZES)
        and all(len(data[key]) == 2 for key in ("pairs", "links", "fixed", "extras")),
        "challenge fields",
    )
    acquire = []
    logical = []
    for k, a in enumerate(t.split("_")):
        g = data["pairs"][k]
        extra = data["extras"][k]
        check(len(g) == len(extra) == 3, "challenge panel")
        for j, d in enumerate(g):
            acquire.append(ac.validate(d, extra[j], rows[a], j, side, mode, wave))
        fixed = data["fixed"][k]
        check(set(fixed) == (set(study.SIZES) if g[2]["eligible"] else set()), "fixed coverage")
        if fixed:
            check(
                all(not b["rules"] and b["projection"][:2] == ["limit", "limit"] for b in fixed.values()),
                "static only",
            )
            logical.append({s: study.science05.validate(b) for s, b in fixed.items()})
        logical.append(
            study.check_link(data["links"][k], g, data["pairs"][1 - k], fixed, data["fixed"][1 - k])
        )
    for result in [
        *data["fixed"],
        *(link[stage]["scores"] for link in data["links"] for stage in study.STAGES),
    ]:
        for record in result.values():
            for r in [*record["rules"].values(), *(y for pair in record["scores"].values() for y in pair)]:
                check(r["finish"] == "eos" or r["error"] != "ok", "truncated decision")
    observed = {s: ac.validate_judge(data["judges"][s], s) for s in study.SIZES}
    check(study.add(*logical) == observed, "challenge metering")
    return study.add(*acquire, observed)


def check_block(b, p, rows, name, job):
    check(
        set(b) == {"name", "batch", "owner", "usage", "cost", "seconds", "data"}
        and b["name"] == name
        and b["batch"] == p["batch"]
        and validation.number(b["seconds"]),
        "block identity",
    )
    expected = validate(b["data"], rows, job)
    check(b["cost"] == expected and b["usage"] == pp.totals(expected.values()), "wave usage")
