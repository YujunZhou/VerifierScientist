"""Execution side of the online protocol. Only scalar receipts enter the planner."""

import hashlib
import tempfile
import time
from pathlib import Path
from . import calibration, panel
from .campaign import HORIZONS, PARENTS
from .dispatch import FatalError
from .rollout import Team, dump, nonce
from .runtime import put, read, verify_frozen
from .study import check_risk, demo_batch

SCALARS = {"expense", "assemble", "lock", "vote", "finish", "predict", "loss"}
INFERENCE = {"pilot_panel", "search", "survey", "baseline", "monitor", "branch"}


def families(h, d, m):
    keys = m["P"] + m["T"]
    if h.sim:
        return {k: k for k in keys}
    index = read(Path(h.cfg["data"]) / d / "inventory.json")["tasks"]
    return {k: index[k]["family"] for k in keys}


def _write(work, sample):
    put(work / "sample.json", sample)


def _sample(q, key):
    return q.document(key, "sample.json")


def _counts(rows, key):
    return {
        key: sum(x["q_exec"] for x in rows),
        "requests": sum(x["q_requests"] for x in rows),
    }


def _seed(p, mode="short"):
    space = {
        "branch": "choice",
        "pilot_fork": "reference",
        "pilot_panel": "reference",
        "fork_panel": "mechanism",
    }
    return nonce(space[p["kind"]], p["domain"], p["seed"], p["step"], mode)


def _pilot_panel(h, team, m, p, work):
    seed, timing = p["seed"], p["timing"]

    def evaluate(sd, rules=None):
        return panel.evaluate(team, m["P"], timing, sd, h.check, rules=rules)

    result = dict(actual=evaluate(nonce("length", p["domain"], seed)))
    rows = list(result.values())
    if p["anchor"] and not h.sim:
        result["static"] = {}
        result["costs"] = {}
        for arm in ("AA",) if p.get("screen") else ("U", "Soft", "AA", "validation"):
            control = arm in ("AA", "validation")
            started = time.monotonic()
            value = evaluate(
                _seed(p, "validate" if arm == "validation" else "short"),
                ("R", "R" if control else arm),
            )
            result["costs"][arm] = (
                (time.monotonic() - started) * h.cfg["gpus_per_job"] / 3600
            )
            result["static"][arm] = value
            rows.append(value)
        result["noise"] = calibration.proxy_noise(
            team, m["P"], timing, nonce("noise", seed, p["step"]), h.check
        )
        rows.append(result["noise"])
    _write(work, result)
    return _counts(rows, "p_exec")


def _monitor(h, t, tasks, p, work):
    from .open_rules import monitor

    before = p["kind"] == "baseline"
    step = p["step"] if before else p["anchor"]
    current = p["candidate"] if before else p["current"]
    prior = p["current"] if before else p["prior"]
    rows = [
        monitor(
            t,
            tasks,
            p["timing"],
            p["seed"],
            nonce("monitor", step, i),
            current,
            prior,
            h.check,
        )
        for i in range(2)
    ]
    _write(work, rows)
    summary = dict(p_exec=sum(x["p_exec"] for x in rows))
    if before:
        return summary
    old = _sample(h.q, p["before"])
    # The old parent is the only possible restore point, even after a failed check.
    invalid = any(
        x.get("invalid", False) or x.get("severe_regression", False) for x in rows + old
    )
    unavailable = any(x.get(k) is None for x in rows + old for k in ("C", "Y"))
    decline = not unavailable and any(
        all(
            a[k] - b[k] > p.get("band_" + k, 0.02) + 1e-12
            for a, b in zip(old, rows, strict=True)
        )
        for k in ("C", "Y")
    )
    return dict(
        **summary,
        rollback=bool(invalid or unavailable or decline),
        reason="severe"
        if invalid
        else "coverage"
        if unavailable
        else "utility"
        if decline
        else "clear",
    )


def inference(h, t, m, p, work):
    kind = p["kind"]
    if kind == "pilot_panel":
        return _pilot_panel(h, t, m, p, work)
    if kind == "branch":
        sample = panel.evaluate(
            t,
            m["Q"],
            p["timing"],
            _seed(p),
            h.check,
            rules=(p["current"], p["candidate"]),
        )
        _write(work, sample)
        return _counts([sample], "q_exec")
    tasks = dict(T=m["T"], P=m["P"], families=families(h, p["domain"], m))
    if kind == "survey":
        if h.sim:
            result = dict(
                ready=True, reason="fixture", reachable=m["T"], all_families=m["T"]
            )
        else:
            result = calibration.survey(
                t, tasks, p["timing"], nonce("survey", p["domain"]), h.check
            )
        _write(work, result)
        return dict(
            ready=result["ready"],
            reason=result["reason"],
            reachable=len(result["reachable"]),
            **{
                k: result[k]
                for k in (
                    "p_exec",
                    "p_hits",
                    "responders",
                    "pre_harm_rate",
                    "pre_harm_share",
                )
                if k in result
            },
        )
    if kind in ("monitor", "baseline"):
        return _monitor(h, t, tasks, p, work)
    from .open_rules import search

    history = _sample(h.q, p["history"])["history"] if p["history"] else None
    result = search(
        t,
        tasks,
        p["timing"],
        p["seed"],
        p["step"],
        p["current"],
        p["variant"],
        h.check,
        noise=p["noise"],
        history=history,
        branches=p["branches"],
        split_seed=11 if p.get("screen") else None,
    )
    _write(work, result)
    return {k: result[k] for k in ("candidate", "reason", "edits", "p_exec", "t_exec")}


def _fork_task(p):
    if p["kind"] == "pilot_fork":
        mode = p["mode"]
        arm = p["arm"]
        stream = f"pilot:{p['step']}:{mode}" + (":independent" if arm == "AA" else "")
        offsets = (32,) if mode == "long" else HORIZONS
        if p.get("screen"):
            offsets = (p["screen_h"],)
        return dict(
            p, arm="R" if arm == "AA" else arm, stream=stream, rule="0", scale=1.0
        ), offsets
    if p["kind"] == "fork_panel":
        return dict(p, arm="R", stream=f"common-short:{p['step']}", scale=1.0), sorted(
            {1, p["h"]}
        )
    return p, [p["end"] - p["start"]]


def fork(h, p, work):
    """Resume a temporary branch, evaluating nested horizons. No model survives."""
    seed, d, step = p["seed"], p["domain"], p["step"]
    parent = p["parent"]
    if step != (h.q.result(parent)["effective"] if parent else 0):
        raise FatalError("wrong fork parent")
    task, offsets = _fork_task(p)
    factory, m = h._data(d)
    pilot = p["kind"] == "pilot_fork"
    split = "P" if pilot else "Q"
    keys = m[split]
    sd = _seed(p, p.get("mode", "short"))
    base = None if h.sim else h._parent(parent)
    previous = step
    result = {}
    costs = {}
    logs = []
    panels = []
    if p["kind"] == "fork_panel":
        h._engine(seed, policy=base / "actor" / "huggingface" if base else None)
        if h.sim and parent:
            h.m.load(h.q.artifacts(parent) / "fixture.txt")
        if not h.sim:
            verify_frozen(h.q.result("preflight")["digest"], h.m.digest())
        if parent and h.m.digest() != h.q.result(parent)["digest"]:
            raise FatalError("mismatched parent")
        result["static"] = panel.evaluate(
            Team(h.m, factory), keys, p["timing"], sd, h.check, rules=("0", p["rule"])
        )
        panels.append(result["static"])
        if not h.sim:
            h.m.close()
    start = time.monotonic()
    if h.sim and p["kind"] != "fork_panel":
        h._engine(seed)
        if parent:
            h.m.load(h.q.artifacts(parent) / "fixture.txt")
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        for horizon in offsets:
            h.check()
            end = step + horizon
            if h.sim:
                for i in range(previous + 1, end + 1):
                    logs.append(
                        demo_batch(
                            Team(h.m, factory),
                            m["T"],
                            [],
                            seed,
                            i,
                            p["timing"],
                            task["arm"],
                            task["rule"],
                        )
                    )
            else:
                from .model import model_digest
                from .verl_job import frames_for_stage, run_segment

                stage = Path(tmp) / str(end)
                stage.mkdir()
                h._engine(seed, train=True)
                frozen = h.q.result("preflight")["digest"]
                verify_frozen(frozen, h.m.digest())
                team = Team(h.m, factory)
                team.public(m["T"][0])
                rows, coverage = frames_for_stage(
                    h.q.root / "prefixes" / d,
                    team,
                    m,
                    task,
                    seed,
                    previous,
                    end,
                    h.check,
                )
                put(work / f"coverage.{horizon}.json", coverage)
                policy, updates = run_segment(
                    h.cfg,
                    stage,
                    h.m,
                    rows,
                    seed,
                    previous,
                    end,
                    base.parent.parent if base else None,
                    Path(h.cfg["data"]) / d,
                    stream=task["stream"],
                    allow_ties=True,
                )
                logs.extend(updates)
                digest = dict(h.m.digest(), adapter=model_digest(policy))
                h.m.close()
                h._engine(seed, policy=policy)
                if h.m.digest() != digest:
                    raise FatalError("branch export mismatch")
                base = policy.parent.parent
            sample = panel.evaluate(Team(h.m, factory), keys, p["timing"], sd, h.check)
            if not h.sim:
                h.m.close()
            panels.append(sample)
            result[str(horizon)] = sample
            costs[str(horizon)] = (
                (time.monotonic() - start) * h.cfg.get("gpus_per_job", 0) / 3600
            )
            previous = end
    put(work / "updates.json", logs)
    _write(work, panels[-1] if p["kind"] == "branch" else dict(result, costs=costs))
    return dict(
        **_counts(panels, split.lower() + "_exec"),
        n_suffix=sum(x["branches"] for x in logs),
        ties=sum(x.get("informative") == 0 for x in logs),
    )


def _assemble(q, p, work):
    name = p["domain"] + ".pilot." + str(p["seed"])

    def sample(suffix):
        k = name + "." + suffix
        if k not in p["items"]:
            raise FatalError("undeclared calibration input")
        return _sample(q, k)

    panels = {}
    steps = []
    noise = []
    trials = []
    validation = []
    for step in p["points"]:
        if step:
            k = f"{name}.R.{step}"
            steps.extend(q.document(k, "families.json"))
            if len(steps) != step:
                raise FatalError("incomplete family log")
        packet = sample(f"measure.{step}")
        panels[str(step)] = packet["actual"]
        if step not in PARENTS or "static" not in packet:
            continue
        noise.append(packet["noise"]["noise"])
        for label in ("U", "Soft", "AA", "validation"):
            valid = label == "validation"
            arm = "AA" if valid else label
            pairs = {}
            costs = {"0": packet["costs"][label]}
            for mode in ("validate",) if valid else ("short", "long"):
                a, b = [sample(f"fork.{step}.{key}.{mode}") for key in ("R", arm)]
                for horizon in (32,) if mode == "long" else HORIZONS:
                    k = str(horizon)
                    pairs[k] = [a[k], b[k]]
                    costs[k] = a["costs"][k] + b["costs"][k]
            (validation if valid else trials).append(
                dict(
                    arm=arm,
                    parent=step,
                    static=packet["static"][label],
                    forks=pairs,
                    pilot_costs=costs,
                )
            )
    _write(
        work,
        dict(
            seed=p["seed"],
            panels=panels,
            steps=steps,
            trials=trials,
            noise=noise,
            validation=validation,
        ),
    )
    return dict(steps=len(steps), contrasts=len(trials))


def _lock(h, p, work):
    if p.get("stop"):
        result = dict(ready=False, reason=p["stop"])
    elif p.get("screen"):
        from .screen import lock

        result = lock(h.q, p)
    elif h.sim:
        result = dict(
            ready=True,
            reason="fixture",
            B=1,
            N=2,
            h=1,
            threshold=0.03,
            noise=1e-6,
            default="Static",
            A=3,
            W=1,
            L=1,
            budget=calibration.budget(2, 1, 1),
        )
    else:
        sample = _sample(h.q, p["survey"])
        result = calibration.lock(
            [_sample(h.q, k) for k in p["roots"]],
            sample["reachable"],
            all_families=sample["all_families"],
            p_budget=p["p_budget"],
        )
        if result["N"] > p["cap"]:
            raise FatalError("pilot exceeded horizon cap")
    _write(work, result)
    summary = {k: v for k, v in result.items() if not isinstance(v, (list, dict))}
    summary.update(
        p_budget=p.get("p_budget", 0),
        timing=p["timing"],
        plateau=result.get("length", {}).get("plateau"),
        attempt_limit=(result.get("budget") or {}).get("attempts", 0),
    )
    return summary


def _predict(q, p, work):
    # This reducer has no access to the values of the long forks.
    short = {label: _sample(q, row["short"]) for label, row in p["labels"].items()}
    ref = short["R"]
    h = str(p["h"])
    line = p["threshold"]
    choices = {}
    table = {}
    for label, packet in short.items():
        static = packet["static"]
        d = panel.decide(static["old"], static["new"], line)
        entry = {
            "static": d,
            "step": panel.decide(ref[h], packet[h], line),
            "one": panel.decide(ref["1"], packet["1"], line),
        }
        table[label] = entry
    for method in ("fit", "cov", "static", "one", "step"):
        values = {"R": 0.0}
        for label, entry in table.items():
            if label == "R":
                continue
            if method in ("fit", "cov"):
                cmp = entry["static"]
                if cmp["coverage"]:
                    value = cmp["changes"].get(method)
                    if value is not None:
                        values[label] = -value if method == "fit" else value
            elif entry[method]["accept"]:
                values[label] = entry[method]["delta"]
        choices[method] = max(values, key=values.get)
    _write(work, dict(choices=choices, table=table))
    return dict(
        candidates=len(short), abstentions=sum(k == "R" for k in choices.values())
    )


def _loss(q, p, work):
    sealed = _sample(q, p["predictions"])
    values = {k: q.result(v)["eval"] for k, v in p["values"].items()}
    ref = values["R"]
    if any(v["S"] is None for v in values.values()):
        return dict(unsupported=1)
    safe = {k for k, v in values.items() if check_risk(ref, v)} | {"R"}
    best = max(values[k]["S"] for k in safe)
    details = {}
    output = dict(candidates=len(values), unsupported=int(len(values) < 2))
    for method, label in sealed["choices"].items():
        ok = label in safe
        chosen = values[label]["S"] if ok else ref["S"]
        detail = dict(
            regret=best - chosen,
            guard_fail=int(not ok),
            abstained=int(label == "R"),
            missed=int(label == "R" and best > ref["S"] + 1e-12),
            wrong=int(label != "R" and (not ok or chosen <= ref["S"])),
        )
        details[method] = dict(detail, choice=label)
        output.update({f"{method}_{k}": v for k, v in detail.items()})
    _write(work, dict(values=values, best=best, details=details))
    return output


def _finish(q, p, work):
    names = list(dict.fromkeys(p["states"] + p["events"] + p["branches"]))
    records = {k: q.result(k) for k in names}
    timeline = []
    for k in names:
        node = q.payload(k)
        timeline.append(
            dict(
                job=k,
                kind=node["kind"],
                parent=node.get("parent"),
                step=node.get("step", node.get("start")),
                end=node.get("end"),
                rule=node.get("rule"),
                result=records[k],
            )
        )
    _write(work, timeline)
    costs = {
        metric: sum(r.get(metric, 0) for r in records.values())
        for metric in (
            "p_exec",
            "q_exec",
            "t_exec",
            "n_suffix",
            "ties",
            "native_suffixes",
            "seconds",
        )
    }
    costs["elapsed_sum"] = costs.pop("seconds")
    return dict(
        **costs,
        rule_digest=hashlib.sha256(p["rule"].encode()).hexdigest(),
        ledger=hashlib.sha256(dump(timeline).encode()).hexdigest(),
        attempts=p["attempts"],
        adopted=p["adopted"],
        rollbacks=p["rollbacks"],
        effective=p["horizon"],
        audits=sum(r["kind"] == "search" for r in timeline),
        extra_steps=sum(
            q.payload(k)["end"] - q.payload(k)["start"] for k in p["states"]
        )
        - p["horizon"],
    )


def scalar(h, p, work):
    q = h.q
    kind = p["kind"]
    if kind == "expense":
        spent = p["spent_seconds"] + (
            q.result(p["parent"])["seconds"] if p["extra_steps"] else 0.0
        )
        gap = p["target_seconds"] - spent
        return dict(
            elapsed_sum=spent,
            residual_seconds=gap,
            extra_steps=p["extra_steps"],
            matched=int(abs(gap) <= 0.1 * p["target_seconds"]),
        )
    if kind == "assemble":
        return _assemble(q, p, work)
    if kind == "lock":
        return _lock(h, p, work)
    if kind == "finish":
        return _finish(q, p, work)
    if kind == "predict":
        return _predict(q, p, work)
    if kind == "loss":
        return _loss(q, p, work)
    samples = [_sample(q, k) for k in p["branches"]]
    if len(samples) == 1:
        samples = [samples[0]["old"], samples[0]["new"]]
    result = panel.decide(*samples, p["threshold"])
    _write(work, result)
    return dict(accept=result["accept"])
