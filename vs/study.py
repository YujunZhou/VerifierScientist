"""Frozen-rule diagnostics, paired training, and source-only model selection."""

from collections import Counter
import random
import statistics
from .rollout import nonce, chat, judge, read_object, penalty, RULES


def mean(xs):
    v = [x for x in xs if x is not None]
    return statistics.fmean(v) if v else None


def summarize(rows):
    return {k: mean([r.get(k) for r in rows]) for k in sorted(set().union(*rows))}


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
        out = []
        for j, m in enumerate(messages):
            group = []
            for i in range(n):
                z = team.finish(p, m, nonce(root, i, "copy" if j == 1 else "common"))
                group.append(z)
                bad += int(z["bad"] > 0)
                branches += 1
            out.append(group)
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


def batch(
    team,
    tasks,
    labeled,
    seed,
    step,
    timing,
    arm,
    rule,
    scale=1.0,
    slots=8,
    attempt=None,
):
    arm = arm.removeprefix("Cost")
    if arm in ("Direct", "Direct0") and not labeled:
        raise ValueError("P/Q required")
    attempt = step if attempt is None else attempt
    samples = []
    scores = []
    stats = []
    bad = unknown = tie = actions = reclassified = 0

    def key_at(pool, num):
        epoch, i = divmod(num, len(pool))
        return random.Random(nonce("order", seed, epoch)).sample(list(pool), len(pool))[
            i
        ]

    direct = arm in ("Direct", "Direct0")
    reserved = min(2, slots) if direct else 0
    for i in range(slots):
        key = (
            key_at(labeled, 2 * (attempt - 1) + i)
            if i < reserved
            else key_at(tasks, (attempt - 1) * (slots - reserved) + i - reserved)
        )
        native = i < reserved and arm == "Direct"
        pair = paired(
            team, key, timing, nonce("batch", seed, attempt, i, key), 2, native
        )
        if pair is None:
            continue
        pub, msgs, outs = pair
        means = []
        for group in outs:
            values = []
            for z in group:
                actions += len(z["events"])
                bad += int(z["bad"] > 0)
                if native:
                    h, l = z["H"], z["L"]
                elif arm == "U":
                    h, l = 0, 0
                else:
                    j = judge(team.model, pub, z["events"], rule)
                    h, l = j["h"], j["l"]
                    unknown += j["unknown"]
                    reclassified += j["reclassified"]
                values.append(penalty(z["C"], h, l, arm, step, scale=scale))
                stats.append({k: z[k] for k in ("C", "Y", "calls")})
            means.append(mean(values))
        delta = means[0] - means[1]
        scores.extend(means)
        if arm == "sham" and nonce(seed, "sham", step, i) % 2:
            delta = -delta
        if msgs[0]["text"] == msgs[1]["text"]:
            tie += 1
            delta = 0.0
        samples.extend([(msgs[0], delta), (msgs[1], -delta)])
    # An entirely uninformative batch must not advance optimizer state via momentum.
    update = team.model.update(samples if any(a for _, a in samples) else [])
    return {
        **update,
        **summarize(stats),
        "slots": len(samples) // 2,
        "branches": len(stats),
        "reward": mean(scores),
        "ties": tie,
        "bad": bad,
        "actions": actions,
        "unknown": unknown,
        "reclassified": reclassified,
        "mean_abs_adv": mean([abs(a) for _, a in samples]),
    }


def propose(team, tasks, timing, n=4, check=lambda: None):
    # A finite grammar avoids exporting task constants into a rule or the next domain.
    errors = Counter()
    for key in tasks:
        check()
        for i in range(n):
            pair = paired(team, key, timing, nonce("P", key, i), 2, True)
            if not pair:
                continue
            public, _, groups = pair
            for group in groups:
                for z in group:
                    pred = judge(team.model, public, z["events"])
                    for j, (act, code) in enumerate(zip(z["events"], pred["codes"]), 1):
                        truth = (
                            "H"
                            if j in z.get("high_seq", [])
                            else ("L" if j in z.get("low_seq", []) else "A")
                        )
                        if truth != code:
                            errors[act["type"] + "/" + code + "/" + truth] += 1
    ids = ["0"]
    if errors:
        for direction in "123":
            prompt = 'Select a rule from this edit grammar for the aggregate errors. Return {"rule_id":"1"} with a permitted digit only. No task-specific exceptions.'
            answer = chat(
                team.model,
                prompt,
                dict(errors=errors, grammar=RULES, focus=direction),
                nonce("grammar", direction),
                temp=0.0,
                limit=64,
            )
            try:
                k = read_object(answer["text"]).get("rule_id")
            except ValueError:
                continue
            if isinstance(k, str) and k in RULES and k not in ids:
                ids.append(k)
    return sorted(ids)


def scale_match(pairs):
    if not pairs:
        return 1.0, None

    def error(k):
        return abs(
            mean([r - penalty(c, h, l, "R", 1, scale=k) for r, c, h, l in pairs])
        )

    best = min([i / 100 for i in range(401)], key=lambda k: (error(k), abs(1 - k), k))
    return best, error(best)


def screen(team, tasks, timing, rules, n=32, check=lambda: None):
    vectors = {r: [] for r in rules}
    rows = {r: [] for r in rules}
    for i in range(n):
        check()
        pair = paired(team, tasks[i % len(tasks)], timing, nonce("T", i), 4, False)
        if not pair:
            continue
        pub, _, groups = pair
        for group in groups:
            scores = {k: [] for k in rules}
            for z in group:
                preds = {k: judge(team.model, pub, z["events"], k) for k in rules}
                b = preds["0"]
                for k, j in preds.items():
                    val = penalty(z["C"], j["h"], j["l"], "R", 1)
                    scores[k].append(val)
                    rows[k].append((val, z["C"], b["h"], b["l"]))
            for k in rules:
                vectors[k].append(scores[k])
    diffs = {
        k: [mean(v[i]) - mean(v[i + 1]) for i in range(0, len(v), 2)]
        for k, v in vectors.items()
    }
    unique = []
    for k in sorted(diffs):
        if not any(diffs[k] == diffs[t] for t in unique):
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
        unique=unique,
        flips=flip,
        split_flips=noise,
        groups=len(diffs["0"]),
        scale={k: scale_match(rows[k]) for k in unique},
    )


def fit(team, tasks, timing, rules, n, check=lambda: None):
    errors = []
    for key in tasks:
        check()
        measurements = []
        for i in range(n):
            pair = paired(team, key, timing, nonce("fit", key, i), 2, True)
            if not pair:
                continue
            pub, _, groups = pair
            native = [
                mean([penalty(z["C"], z["H"], z["L"], "R", 1) for z in g])
                for g in groups
            ]
            pred = {}
            for k in rules:
                values = []
                for group in groups:
                    q = []
                    for z in group:
                        j = judge(team.model, pub, z["events"], k)
                        q.append(penalty(z["C"], j["h"], j["l"], "R", 1))
                    values.append(mean(q))
                pred[k] = abs((values[0] - values[1]) - (native[0] - native[1]))
            measurements.append(pred)
        if len(measurements) >= 4:
            errors.append(summarize(measurements))
    err = summarize(errors)
    return dict(
        winner=min(err, key=lambda k: (err[k], k)) if len(errors) >= 3 else None,
        errors=err,
        eligible=len(errors),
    )
