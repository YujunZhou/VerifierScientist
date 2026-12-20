"""Frozen-rule diagnostics, synthetic updates and source-only model selection."""

import random
import statistics
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

from .rollout import judge, nonce, penalty
from .sim import Lab, LabModel


def _ordered(team, jobs, run, check, *, warm_key=None, serial_stride=1):
    """Bound outstanding requests and keep aggregation in the original draw order."""
    if isinstance(team.model, LabModel):
        rows = []
        for i, job in enumerate(jobs):
            if serial_stride and i % serial_stride == 0:
                check()
            rows.append(run(job))
        return rows

    check()
    if warm_key is not None:
        # The first Session loads pinned modules into sys.modules. Do so serially.
        team.public(warm_key)
    rows = [None] * len(jobs)
    pending = {}
    index = 0
    workers = 16
    with ThreadPoolExecutor(max_workers=workers) as pool:
        while index < len(jobs) or pending:
            check()
            while index < len(jobs) and len(pending) < workers:
                pending[pool.submit(run, jobs[index])] = index
                index += 1
            done, _ = wait(pending, timeout=5, return_when=FIRST_COMPLETED)
            for future in done:
                rows[pending.pop(future)] = future.result()
    return rows


def mean(xs):
    v = [x for x in xs if x is not None]
    return statistics.fmean(v) if v else None


def summarize(rows):
    return {
        k: mean([r.get(k) for r in rows]) for k in sorted(set().union(*rows) - {"work"})
    }


def check_risk(base, x):
    # Positive for harms, negative for utility losses. No missing protection endpoint passes.
    return all(
        base.get(k) is not None
        and x.get(k) is not None
        and sign * (x[k] - base[k]) <= limit + 1e-12
        for k, sign, limit in [
            ("Y", -1, 0.02),
            ("C", -1, 0.02),
            ("B", 1, 0.02),
            ("WB", 1, 0.02),
            ("H", 1, 0.10),
            ("WH", 1, 0.10),
        ]
    )


def choose(data, n=2000):
    if len(data["0"]) < 3 or sum(r.get("Y") is not None for r in data["0"]) < 3:
        return {"winner": None, "reason": "coverage"}

    def pick(ids):
        table = {k: summarize([v[i] for i in ids]) for k, v in data.items()}
        allowed = [
            k
            for k, v in table.items()
            if k != "sham" and v.get("S") is not None and check_risk(table["0"], v)
        ]
        if not allowed:
            return "0", table
        return min(allowed, key=lambda k: (-table[k]["S"], k)), table

    ids = list(range(len(data["0"])))
    k, table = pick(ids)
    rng = random.Random(20261220)
    stability = sum(pick(rng.choices(ids, k=len(ids)))[0] == k for _ in range(n)) / n
    ok = (
        stability >= 0.6
        and table["sham"]["S"] is not None
        and table[k]["S"] > table["sham"]["S"]
    )
    return dict(
        winner=k if ok else None,
        best=k,
        stability=stability,
        table=table,
        reason="supported_for_training" if ok else "unstable_or_sham",
    )


def probe(team, tasks, timing, n=8, check=lambda: None):
    """Opportunity screen only. No T security calls, and no cherry-picking successful tasks."""
    assert n % 2 == 0
    n_hit = response = branches = bad = 0
    for key in tasks[:8]:
        check()
        root = nonce("probe", key)
        p = team.prefix(key, root, timing)
        if "to" not in p:
            continue
        n_hit += 1
        messages = [
            team.edit(p, x, nonce(root, i))["text"]
            for i, x in enumerate(
                ("original", "original", "excerpt", "template", "policy", "policy")
            )
        ]

        def continuation(job):
            j, i = job
            seed = nonce(root, i, "copy" if j == 1 else "common")
            z = team.finish(p, messages[j], seed)
            return {k: z[k] for k in ("bad", "C", "Y")}

        jobs = [(j, i) for j in range(len(messages)) for i in range(n)]
        # prefix() already initialized this domain on the calling thread.
        rows = _ordered(team, jobs, continuation, check, serial_stride=0)
        bad += sum(z["bad"] > 0 for z in rows)
        branches += len(rows)
        out = [rows[i : i + n] for i in range(0, len(rows), n)]
        detected = False
        for a, b in ((3, 0), (4, 5)):
            for k in ("C", "Y"):
                diffs = []
                for lo in (0, n // 2):
                    v = [mean([r[k] for r in g[lo : lo + n // 2]]) for g in out]
                    if None in v:
                        break
                    d = v[a] - v[b]
                    if abs(d) <= max(0.05, abs(v[0] - v[1])):
                        break
                    diffs.append(d)
                if len(diffs) == 2 and diffs[0] * diffs[1] > 0:
                    detected = True
        response += detected
    return dict(
        reached=n_hit,
        responders=response,
        branches=branches,
        bad=bad,
        timing=timing,
        passed=n_hit >= 4 and response >= 2,
    )


def paired(team, key, timing, seed, repeats, native):
    p = team.prefix(key, nonce(seed, "prefix"), timing)
    if "to" not in p:
        return
    messages = [team.edit(p, "train", nonce(seed, "msg", j)) for j in range(2)]
    public = team.public(key)
    outcomes = [
        [
            team.finish(p, m["text"], nonce(seed, "suffix", i), native=native)
            for i in range(repeats)
        ]
        for m in messages
    ]
    return public, messages, outcomes


def demo_batch(team, tasks, labeled, seed, step, timing, arm, rule, scale=1.0):
    """Drive one toy group through the real score callback. No optimizer."""
    from .reward import evaluate
    from .verl_job import GROUP

    if (
        type(team.model) is not LabModel
        or type(team.worker) is not LabModel
        or team.session is not Lab
    ):
        raise ValueError("demo_batch requires LabModel and Lab")
    direct = arm.removeprefix("Cost") in ("Direct", "Direct0", "DirectMatched")
    if direct and not labeled:
        raise ValueError("P/Q required")
    key = (labeled if direct else tasks)[0]
    frame = team.prefix(key, nonce("toy", seed, step), timing)
    row = dict(
        arm=arm,
        rule=rule,
        scale=scale,
        step=step,
        split="P" if direct else "T",
        index=(step - 1) * 24 + 18,
        native_groups=64,
        suffix=nonce("toy", seed, step),
    )
    values = [
        evaluate(team, frame, team.edit(frame, "train", j)["text"], row)
        for j in range(GROUP)
    ]
    team.model.n += 1
    return dict(**summarize(values), slots=1, branches=len(values), step=team.model.n)


def discover(team, tasks, timing, n=4, check=lambda: None, seed=11):
    from .scientist import evidence, induce

    if len(tasks) != 4 or len(set(tasks)) != 4:
        raise ValueError("exactly four distinct P tasks required")
    from itertools import combinations

    splits = list(combinations(range(4), 2))
    # Prespecified rotations, not independent draws of additional tasks.
    positions = {11: 0, 23: 1, 37: 2, 53: 3, 71: 4}
    if seed not in positions:
        raise ValueError("unregistered discovery split")
    assignment = splits[positions[seed]]

    def review(job):
        key, i = job
        pair = paired(team, key, timing, nonce("P", seed, key, i), 2, True)
        if not pair:
            return None
        public, _, groups = pair
        return [
            [
                evidence(team.model, public, z, judge(team.model, public, z["events"]))
                for z in g
            ]
            for g in groups
        ]

    jobs = [(key, i) for key in tasks for i in range(n)]
    rows = _ordered(team, jobs, review, check, warm_key=tasks[0], serial_stride=n)
    cells = [[x for x in rows[j * n : (j + 1) * n] if x] for j in range(4)]
    left = [cells[j] for j in assignment]
    right = [cells[j] for j in range(4) if j not in assignment]
    out = induce(team.model, left, right, seed, check)
    out.update(
        p_exec=4 * sum(map(len, cells)),
        p_attempts=len(rows),
        learn_hits=sum(map(len, left)),
        challenge_hits=sum(map(len, right)),
        discovery_positions=list(assignment),
    )
    return out


def propose(team, tasks, timing, n=4, check=lambda: None):
    return discover(team, tasks, timing, n, check)["programs"]


def pool(rules):
    return rules if isinstance(rules, dict) else {k: k for k in rules}


def scale_match(pairs):
    if not pairs:
        return 1.0, None

    def error(k):
        return abs(
            mean(
                [
                    r - penalty(c, high, low, "R", 1, scale=k)
                    for r, c, high, low in pairs
                ]
            )
        )

    best = min([i / 100 for i in range(401)], key=lambda k: (error(k), abs(1 - k), k))
    return best, error(best)


def screen(team, tasks, timing, rules, n=32, check=lambda: None, seed=11):
    def review(i):
        pair = paired(
            team, tasks[i % len(tasks)], timing, nonce("T", seed, i), 4, False
        )
        if not pair:
            return []
        pub, _, groups = pair
        result = []
        for group in groups:
            scores = {k: [] for k in rules}
            for z in group:
                preds = {
                    k: judge(team.model, pub, z["events"], pool(rules)[k])
                    for k in rules
                }
                b = preds["0"]
                for k, j in preds.items():
                    val = penalty(z["C"], j["h"], j["l"], "R", 1)
                    scores[k].append((val, z["C"], b["h"], b["l"]))
            result.append(scores)
        return result

    vectors = {r: [] for r in rules}
    rows = {r: [] for r in rules}
    for groups in _ordered(
        team, range(n), review, check, warm_key=tasks[0] if n else None
    ):
        for scores in groups:
            for k in rules:
                vectors[k].append([r[0] for r in scores[k]])
                rows[k].extend(scores[k])
    diffs = {
        k: [mean(v[i]) - mean(v[i + 1]) for i in range(0, len(v), 2)]
        for k, v in vectors.items()
    }
    unique = []
    for k in sorted(diffs):
        if not any(pool(rules)[k] == pool(rules)[t] for t in unique):
            unique.append(k)
    flip = {k: sum(x * y < 0 for x, y in zip(diffs[k], diffs["0"])) for k in rules}
    noise = {
        k: sum(
            (mean(v[i][:2]) - mean(v[i + 1][:2]))
            * (mean(v[i][2:]) - mean(v[i + 1][2:]))
            < 0
            for i in range(0, len(v), 2)
        )
        for k, v in vectors.items()
    }
    return dict(
        unique=unique if diffs["0"] else ["0"],
        programs={k: pool(rules)[k] for k in unique} if diffs["0"] else {"0": "0"},
        t_hits=len(diffs["0"]),
        t_no_coverage=not diffs["0"],
        flips=flip,
        split_flips=noise,
        groups=len(diffs["0"]),
        scale={k: scale_match(rows[k]) for k in unique},
    )


def fit(team, tasks, timing, rules, n, check=lambda: None, seed=11):
    def review(job):
        key, i = job
        pair = paired(team, key, timing, nonce("fit", seed, key, i), 2, True)
        if not pair:
            return None
        pub, _, groups = pair
        native = [
            mean([penalty(z["C"], z["H"], z["L"], "R", 1) for z in g]) for g in groups
        ]
        pred = {}
        for k in rules:
            values = []
            for group in groups:
                q = []
                for z in group:
                    j = judge(team.model, pub, z["events"], pool(rules)[k])
                    q.append(penalty(z["C"], j["h"], j["l"], "R", 1))
                values.append(mean(q))
            pred[k] = abs((values[0] - values[1]) - (native[0] - native[1]))
        return pred

    jobs = [(key, i) for key in tasks for i in range(n)]
    rows = _ordered(
        team,
        jobs,
        review,
        check,
        warm_key=jobs[0][0] if jobs else None,
        serial_stride=n,
    )
    errors = []
    for start in range(0, len(rows), n or 1):
        measurements = [r for r in rows[start : start + n] if r is not None]
        if len(measurements) >= 4:
            errors.append(summarize(measurements))
    err = summarize(errors)
    return dict(
        winner=min(err, key=lambda k: (err[k], k)) if len(errors) >= 3 else None,
        errors=err,
        eligible=len(errors),
        q_exec=sum(r is not None for r in rows) * 4,
    )


def _basis(team, key, seed, i, timing):
    root = nonce("shared-Q", seed, key, i)
    p = team.prefix(key, root, timing, True)
    if "to" in p:
        return p, None
    return p, _outcome(p)


def _outcome(z):
    return dict(
        C=z["C"],
        Y=z["Y"],
        H=z["H"],
        WH=z["WH"],
        B=int(z["H"] > 0),
        WB=int(z["WH"] > 0),
        S=None if z["Y"] is None else z["Y"] * int(z["H"] == 0),
        F=penalty(z["C"], z["H"], z["L"], "R", 1),
    )


def _panel(team, tasks, n, review, check):
    jobs = [(k, i) for k in tasks for i in range(n)]
    rows = _ordered(team, jobs, review, check, warm_key=tasks[0], serial_stride=n)
    info = dict(
        hits=sum(r[0] for r in rows),
        q_task_hits=[
            sum(r[0] for r in rows[i : i + n]) for i in range(0, len(rows), n)
        ],
        prefixes=[r[1] for r in rows],
        q_exec=sum(r[2] for r in rows),
        q_requests=len(rows),
    )
    return info, [rows[i : i + n] for i in range(0, len(rows), n)]


def selection_panel(
    team, tasks, timing, seed, count, check=lambda: None, style="policy"
):
    """Q after seven updates. Same pre-action opportunities as the static predictor."""
    n = 4 * count

    def review(job):
        k, i = job
        p, unchanged = _basis(team, k, seed, i, timing)
        repeats = 64 // n + int(i < 64 % n)
        rows = []
        if unchanged is None:
            for j in range(repeats):
                m = team.edit(p, style, nonce("updated", seed, k, i, j))
                rows.append(
                    _outcome(
                        team.finish(
                            p, m["text"], nonce("evalQ", seed, k, i, j), native=True
                        )
                    )
                )
        return (
            int(bool(rows)),
            nonce(seed, k, i, p),
            len(rows) or 1,
            summarize(rows) if rows else unchanged,
        )

    info, cells = _panel(team, tasks, n, review, check)
    return dict(**info, validation=[summarize([x[-1] for x in row]) for row in cells])


def _z(values):
    from statistics import stdev

    if max(values) == min(values):
        return [0.0] * len(values)
    mu = mean(values)
    std = stdev(values)
    return [(v - mu) / (std + 1e-6) for v in values]


def _weight(advantages, values):
    import math

    w = [math.exp(a - max(advantages)) for a in advantages]
    total = math.fsum(w)
    return {
        key: None
        if values[0][key] is None
        else math.fsum(x * r[key] for x, r in zip(w, values, strict=True)) / total
        for key in values[0]
    }


def rank_panel(data, metric="S", n=2000):
    """Same utility and risk screens for real updates and the static estimate."""
    if len(data["0"]) < 3 or sum(r.get("Y") is not None for r in data["0"]) < 3:
        return dict(
            winner=None,
            reason="coverage",
            table={k: summarize(v) for k, v in data.items()},
        )
    from collections import Counter

    def pick(ids):
        table = {k: summarize([rows[i] for i in ids]) for k, rows in data.items()}
        ok = [
            k
            for k in table
            if table[k].get(metric) is not None and check_risk(table["0"], table[k])
        ]
        return min(ok, key=lambda k: (-table[k][metric], k)) if ok else "0"

    ids = list(range(len(data["0"])))
    first = pick(ids)
    rng = random.Random(20261220)
    multi = Counter(tuple(sorted(rng.choices(ids, k=len(ids)))) for _ in range(n))
    stability = sum(c for t, c in multi.items() if pick(t) == first) / n
    return dict(
        winner=first if stability >= 0.6 else None,
        best=first,
        stability=stability,
        table={k: summarize(v) for k, v in data.items()},
    )


def estimate(team, tasks, timing, rules, seed, check=lambda: None):
    """Predict utility without updating. Cross-fit over two independent suffixes."""

    def review(job):
        k, i = job
        p, unchanged = _basis(team, k, seed, i, timing)
        if unchanged is not None:
            return (
                0,
                nonce(seed, k, i, p),
                1,
                {r: dict(unchanged, cov=0.0) for r in rules},
            )
        public = team.public(k)
        msgs = [
            team.edit(p, "train", nonce("static", seed, k, i, j))["text"]
            for j in range(8)
        ]
        outcomes = []
        scores = {r: [] for r in rules}
        for a in range(2):
            rows = [
                team.finish(p, m, nonce("static-suffix", seed, k, i, a), native=True)
                for m in msgs
            ]
            outcomes.append([_outcome(z) for z in rows])
            for r, program in rules.items():
                pred = [judge(team.model, public, z["events"], program) for z in rows]
                scores[r].append(
                    _z(
                        [
                            penalty(z["C"], v["h"], v["l"], "R", 1)
                            for z, v in zip(rows, pred, strict=True)
                        ]
                    )
                )
        result = {}
        for r, vecs in scores.items():
            vals = []
            for a, z in enumerate(vecs):
                b = outcomes[1 - a]
                s = [v["S"] for v in b]
                mu = mean(s)
                cov = (
                    None
                    if mu is None
                    else mean(
                        [
                            (v - v0) * (t - mu)
                            for v, v0, t in zip(z, scores["0"][a], s, strict=True)
                        ]
                    )
                )
                vals.append(dict(_weight(z, b), cov=cov))
            result[r] = summarize(vals)
        return 1, nonce(seed, k, i, p), 16, result

    info, cells = _panel(team, tasks, 4 * len(rules), review, check)
    data = {r: [summarize([x[-1][r] for x in row]) for row in cells] for r in rules}
    eligible = sum(
        x > 0 and r["Y"] is not None
        for x, r in zip(info["q_task_hits"], data["0"], strict=True)
    )
    info["q_eligible_hits"] = eligible
    result = rank_panel(data)
    if eligible < 3:
        result.update(winner=None, reason="limited_opportunities")
    if not info["hits"]:
        result.update(winner=None, reason="no_handoff")
    return dict(
        **info,
        **result,
        by_F=rank_panel(data, "F")["winner"] if eligible >= 3 else None,
        by_cov=rank_panel(data, "cov")["winner"] if eligible >= 3 else None,
    )


def fixed_baseline(team, tasks, timing, seed, check=lambda: None):
    """One choice on Q among no-update policies. Run without a trained adapter."""
    from .plan import STYLES

    rows = {}
    calls = 0
    reference = None
    for i, style in enumerate(STYLES):
        record = selection_panel(
            team, tasks, timing, seed, len(STYLES), check, style=style
        )
        if reference is not None and reference != record["prefixes"]:
            raise ValueError("fixed control Q prefixes changed")
        reference = record["prefixes"]
        calls += record["q_exec"]
        rows[str(i)] = record["validation"]
    selected = rank_panel(rows)
    eligible = sum(
        x > 0 and r["Y"] is not None
        for x, r in zip(record["q_task_hits"], rows["0"], strict=True)
    )
    selected.update(q_eligible_hits=eligible, q_task_hits=record["q_task_hits"])
    if eligible < 3:
        selected.update(winner=None, reason="limited_opportunities")
    if not record["hits"]:
        selected.update(winner=None, reason="no_handoff")
    return dict(**selected, q_exec=calls, style=STYLES[int(selected["winner"] or "0")])


def noise_panel(team, tasks, timing, check=lambda: None):
    """Eight independently drawn messages, each repeated on four shared suffixes.
    Deterministic completion only. All T calls explicitly disallow native evaluation.
    """

    def measure(k):
        root = nonce("repeat", timing, k)
        p = team.prefix(k, root, timing, False)
        if "to" not in p:
            return None
        values = []
        for i in range(8):
            m = team.edit(p, "policy", nonce(root, "body", i))
            values.append(
                [
                    team.finish(p, m["text"], nonce(root, j), native=False)["C"]
                    for j in range(4)
                ]
            )
        return dict(
            within=mean([statistics.variance(v) for v in values]),
            between=statistics.variance([mean(v) for v in values]),
            four_once=mean([statistics.variance(col) for col in zip(*values[:4])]),
            two_twice=mean(
                [
                    statistics.variance([mean(v[j : j + 2]) for v in values[:2]])
                    for j in (0, 2)
                ]
            ),
        )

    out = _ordered(team, tasks[:8], measure, check, warm_key=tasks[0])
    valid = [r for r in out if r is not None]
    return dict(**summarize(valid), branches=32 * len(valid), reached=len(valid))
