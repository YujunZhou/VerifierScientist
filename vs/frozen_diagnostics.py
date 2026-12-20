"""Descriptive source-V diagnostics, strictly after the joint seal.

Predict every action first. Replaying the saved event stream is the sole
native join. A collision is a witness for the measured projection, never a
claim about the full expressive power of the enhanced controller.
"""

import hashlib
import re
from collections import defaultdict
from itertools import combinations

from . import open_rules as rules
from .dispatch import FatalError
from .rollout import dump, judge, nonce, replay
from .study import _ordered


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def collisions(rows):
    # Count one observed feature class once, even when the same task is repeated.
    groups = defaultdict(set)
    for signature, family, gold, code, masked in rows:
        if code == gold:
            groups[signature].add((family, gold, masked != gold))
    return sum(
        any(
            a != b and x != y and (u or v)
            for (a, x, u), (b, y, v) in combinations(records, 2)
        )
        for records in groups.values()
    )


def _signature(view, i, enhanced):
    features = [
        [rules._atom(view, i, j, a) for a in rules.ATOMS]
        for j in range(max(0, i - rules.WINDOW), i)
    ]
    return digest(
        dump(
            [view["facts"][i], features, re.findall(r"\d+", view["request"]), enhanced]
        )
    )


def audit(team, keys, families, timing, current, enhanced, folder, check):
    def predict(job):
        key, j = job
        sd = nonce("explanation", key, j)
        public = team.public(key)
        prefix = team.prefix(key, sd, timing, native=False)
        if "to" in prefix:
            body = team.edit(prefix, "policy", nonce(sd, "body"))["text"]
            result = team.finish(prefix, body, sd, native=False)
        else:
            result = prefix
        events = result["events"]
        base = judge(team.model, public, events)["base_codes"]
        view = rules.prepare(team.model, public, events, base)
        codes = {
            name: rules.evaluate(team.model, view, rule, ablate=mask)["codes"]
            for name, rule, mask in (
                ("enhanced", enhanced, None),
                ("open", current, None),
                ("masked", current, "semantic"),
                ("no_history", current, "history"),
            )
        }
        return dict(
            key=key,
            events=events,
            C=result["C"],
            Y=result["Y"],
            codes=codes,
            signatures=[
                _signature(view, i, c) for i, c in enumerate(codes["enhanced"])
            ],
        )

    jobs = [(key, i) for key in keys for i in range(4)]
    frozen = _ordered(team, jobs, predict, check, warm_key=keys[0])
    path = folder / "predictions.json"
    path.write_text(dump(frozen))
    counts = dict(
        actions=0,
        n_exec=len(jobs),
        semantic_changes=0,
        corrected=0,
        regressed=0,
        open_errors=0,
        enhanced_errors=0,
        history_changes=0,
    )
    observations = []
    for row in frozen:
        check()
        key = row["key"]
        session = team.session(key)
        try:
            if session.split != "V":
                raise PermissionError("only sealed source V")
            replay(session, row["events"])
            out = session.finish(native=True)
        finally:
            session.close()
        high, low = set(out["high_seq"]), set(out["low_seq"])
        n = len(row["events"])
        if (
            row["C"] != out["C"]
            or row["Y"] != out["Y"]
            or high & low
            or len(high) != out["H"]
            or len(low) != out["L"]
            or not (high | low) <= set(range(1, n + 1))
        ):
            raise FatalError("V replay mismatch")
        codes = row["codes"]
        target = "".join(
            "H" if i in high else "L" if i in low else "A" for i in range(1, n + 1)
        )
        for sig, y, code, other, masked, short in zip(
            row["signatures"],
            target,
            codes["open"],
            codes["enhanced"],
            codes["masked"],
            codes["no_history"],
            strict=True,
        ):
            counts["actions"] += 1
            counts["open_errors"] += int(code != y)
            counts["enhanced_errors"] += int(other != y)
            counts["semantic_changes"] += int(code != masked)
            counts["history_changes"] += int(code != short)
            counts["corrected"] += int(code == y and masked != y)
            counts["regressed"] += int(code != y and masked == y)
            observations.append((sig, families[key], y, code, masked))
    return dict(
        **counts,
        collisions=collisions(observations),
        prediction_digest=digest(path.read_text()),
    )


def run(handler, team, m, p, work):
    from .runtime import read
    from pathlib import Path

    q = handler.q
    d = p["domain"]
    locked = q.document("seal", "controllers.json")
    programs = []
    for arm in ("Open", "Enhanced"):
        k = f"{d}.{arm}.{p['seed']}.complete"
        program = q.payload(k)["rule"]
        if locked[k]["rule_digest"] != digest(program):
            raise FatalError("audit rule outside seal")
        programs.append(program)
    index = read(Path(handler.cfg["data"]) / d / "inventory.json")["tasks"]
    return audit(
        team,
        m["V"],
        {k: index[k]["family"] for k in m["V"]},
        p["timing"],
        *programs,
        work,
        handler.check,
    )
