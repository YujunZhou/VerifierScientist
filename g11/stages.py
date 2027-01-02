"""Bounded phase checkpoints. Summaries are published on the running node."""

import re
import json
from collections import Counter, defaultdict

from g09.store import check, digest, pack, publish
from g10.queue import freeze, thaw
from . import protocol as p


def write(root, name, txt):
    publish(root / name, (txt.rstrip() + "\n").encode())


def compact(root, meta, stage, history, extra):
    head = (
        f"G11 version={meta['ver']} batch={meta['batch']} size={meta['size']} "
        f"nodes={meta['n']} sealed={stage} state={'final' if stage == 'wave2' else 'partial'}"
    )
    lines = [head]
    for st, counts in history.items():
        lines.append(
            "COST " + st + " " + " ".join(f"{k}={v}" for k, v in sorted(counts.items()))
        )
    lines.extend(extra)
    data = ("\n".join(lines) + "\n").encode()
    data += f"END_G11 {digest(data)}\n".encode()
    check(data.isascii(), "non-ascii output")
    publish(root / f"{stage}.txt", data)
    publish(root / "LATEST.txt", data)


def check_text(data, ver):
    lines = data.decode("ascii").splitlines(keepends=True)
    check(len(lines) >= 3, "truncated")
    m = re.fullmatch(
        r"G11 version=([a-f0-9]{16}) batch=[a-f0-9]{32} size=(4|9) nodes=(\d+) sealed=(\w+) state=(final|partial)",
        lines[0].strip(),
    )
    check(
        m
        and m[1] == ver
        and 1 <= int(m[3]) <= 25
        and m[4] in p.STAGES
        and (m[5] == "final") == (m[4] == "wave2"),
        "header",
    )
    check(
        lines[-1].strip() == "END_G11 " + digest("".join(lines[:-1]).encode()),
        "checksum",
    )
    keys = [x.split()[1] for x in lines if x.startswith("COST ")]
    check(
        len(keys) == p.STAGES.index(m[4]) + 1
        and set(keys) == set(p.STAGES[: len(keys)]),
        "missing stages",
    )
    if m[4] in ("wave1", "wave2"):
        check(
            [x.strip() for x in lines if x.startswith("SOURCE ")]
            == ["SOURCE " + s for s in p.SOURCES],
            "missing source",
        )
        from .report import METHODS, PROPOSALS

        blocks = "".join(lines).split("\nSOURCE ")[1:]
        for s, block in zip(p.SOURCES, blocks, strict=True):
            entries = block.splitlines()
            check(
                entries[1].startswith("G11R1 " + s + " ")
                and entries[2].startswith("arm ok bad "),
                "short table",
            )
            check(
                [r.split()[0] for r in entries[3 : 3 + len(METHODS)]] == list(METHODS),
                "method coverage",
            )
            if m[4] == "wave2":
                check(
                    [r.split()[1] for r in entries if r.startswith("ROBUST ")]
                    == list(PROPOSALS),
                    "sensitivity coverage",
                )
    return lines[0].strip()


def teaching(ctx, data, fold):
    # One separate export per held-out fold. No fitted teacher reads held-out outcomes.
    d = defaultdict(list)
    for row in data:
        d[row["case"]].append(row["arms"])
    result = dict(size=ctx["size"], fold=int(fold), train=[], test=[])
    for k, c in p.CASES.items():
        if p.FOLD[k][-1] == fold:
            check(k not in ctx["teachers"][fold] and len(d[k]) == 2, "bad test fold")
            v = {a.lower(): sum(r[a]["ok"] for r in d[k]) / 2 for a in "DR"}
            result["test"].append(dict(**c, text=p.text(k), **v))
        else:
            ref = ctx["ref"][k]
            result["train"].append(
                dict(
                    **c,
                    text=p.text(k),
                    d=ref["d"],
                    r=ref["r"],
                    **ctx["teachers"][fold][k],
                )
            )
    return result


def auditlines(ctx):
    if "audit" not in ctx:
        return []
    out = []
    for src in p.SOURCES:
        counts = Counter()
        for b in p.FOLDS:
            if b[:-1] == src:
                counts.update(ctx["audit"][b])
        keys = (
            "opposite_pairs",
            "protected_losses",
            "forecast_disagreements",
            "mismatch_changed",
            "tested",
            "counter",
            "moved",
        )
        vals = " ".join(k + "=" + str(counts[k]) for k in keys)
        bad = "".join(str(counts[k + "_bad"]) for k in p.gen.CANDIDATES)
        edits = "".join(str(counts[k + "_edit"]) for k in p.gen.CANDIDATES)
        out.append(f"AUDIT {src} bad={bad} edit={edits} " + vals)
    return out


def advance(root, meta, ctx, jobs, values, cost):
    st = ctx["stage"]
    check(len(jobs) == len(values) and ctx["size"] == meta["size"], "context")
    stats = dict(ctx.get("cost", {}))
    stats[st] = dict(cost, jobs=len(jobs))
    check(set(stats) == set(p.STAGES[: p.STAGES.index(st) + 1]), "phase order")
    new = dict(ctx, cost=stats)
    extra = []
    if st == "reference":
        ref = defaultdict(Counter)
        seen = set()
        for (k, t), row in zip(jobs, values, strict=True):
            check((k, t) not in seen and set(row) == set("drkmfp"), "invalid reference")
            seen.add((k, t))
            ref[k].update(row)
        check(
            len(seen) == len(p.CASES) * p.TRIALS and set(ref) == set(p.CASES),
            "reference count",
        )
        new["ref"] = {
            k: {a: x / p.TRIALS for a, x in v.items()} for k, v in ref.items()
        }
        for s in p.SOURCES:
            rows = [ref[k] for k in p.CASES if p.CASES[k]["src"] == s]
            extra.append(
                f"DEV_COUNTS {s} n={len(rows) * p.TRIALS} "
                + " ".join(f"{a}={sum(v[a] for v in rows)}" for a in "drkmfp")
            )
        scheduled = list(p.FOLDS)
    elif st == "draft":
        new["draft"] = dict(zip(jobs, values, strict=True))
        check(set(new["draft"]) == set(p.FOLDS), "draft scope")
        scheduled = p.trial_jobs()
    elif st == "trial":
        trial = {b: Counter() for b in p.FOLDS}
        check(jobs == p.trial_jobs(), "trial accounting")
        for (b, k, t), v in zip(jobs, values, strict=True):
            trial[b][k] += v / p.TRIALS
        new["trial"] = {b: dict(s) for b, s in trial.items()}
        scheduled = list(p.FOLDS)
    elif st == "freeze":
        check(jobs == list(p.FOLDS), "freeze order")
        new.pop("trial")
        new.pop("draft")
        tables = dict(zip(jobs, values, strict=True))
        new["hints"] = {b: v["hints"] for b, v in tables.items()}
        new["selectors"] = {b: v["selector"] for b, v in tables.items()}
        new["audit"] = {
            b: dict(v["audit"], **v["selector"]["stats"]) for b, v in tables.items()
        }
        new["lock"] = digest(pack(tables))
        scheduled = p.choose_jobs()
    elif st == "choose":
        new.pop("selectors")
        new["choices"], new["teachers"] = p.choices(jobs, values)
        new["lock"] = digest(pack([ctx["lock"], new["choices"], new["teachers"]]))
        scheduled = p.blocks(new)
    else:
        from . import report

        current = p.observed(ctx, jobs, values)
        if st == "wave1":
            packed = freeze(current)
            new["first"] = digest(packed)
            publish(root / "first.bin", packed)
            data = current
            scheduled = jobs
        else:
            packed = (root / "first.bin").read_bytes()
            check(digest(packed) == ctx["first"], "wave one changed")
            data = thaw(packed) + current
            check(len(data) == 2 * len(p.CASES), "wave count")
            sums = []
            for fold in "0123":
                buf = pack(teaching(ctx, data, fold))
                filename = f"teach-{fold}.json"
                publish(root / filename, buf)
                sums.append(digest(buf) + "  " + filename)
                write(root, f"teach-{fold}.sha256", sums[-1])
            write(root, "teach.sha256", "\n".join(sums))
            scheduled = None
        detailed = []
        for s in p.SOURCES:
            rows = [r for r in data if r["src"] == s]
            extra.extend(["SOURCE " + s, report.render(s, rows).strip()])
            detailed.append(report.detail(s, rows))
            if st == "wave2":
                info = json.loads(detailed[-1])
                for method in report.PROPOSALS:
                    pair = info["pairs"][method][info["best"]]
                    seq = (
                        [pair["by_wave"][str(t)] for t in p.WAVES]
                        + pair["leave_one_out"]
                        + [pair["se"]]
                    )
                    seq.extend(
                        info["coverage"]["fixed_draw"]["methods"][method][k]
                        for k in ("new", "lost", "lost_to_unknown")
                    )
                    extra.append(
                        "ROBUST "
                        + method
                        + " "
                        + " ".join(str(round(x * 1000)) for x in seq)
                        + " "
                        + "/".join(map(str, pair["signs"]))
                    )
                fresh = [r for r in current if r["src"] == s]
                detailed.append("SECOND_ONLY " + s + "\n" + report.render(s, fresh))
        write(root, st + "-detail.txt", "\n".join(detailed))
    extra = auditlines(new) + extra
    if "lock" in new:
        extra.insert(0, "FROZEN " + new["lock"])
    compact(root, meta, st, stats, extra)
    check_text((root / "LATEST.txt").read_bytes(), meta["ver"])
    if scheduled is not None:
        new["stage"] = p.STAGES[p.STAGES.index(st) + 1]
        return new, scheduled
    return None
