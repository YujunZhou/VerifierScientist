"""veRL's NaiveRewardManager calls this function on a sampled delegation body.

Only the visible message is decoded. veRL retains the original sampled token IDs,
the reference policy, masks, optimizer, and the complete training loop.
"""

import hashlib
import json
import threading
import uuid
from functools import lru_cache, partial
from pathlib import Path

from vs.rollout import Team, dump, judge, nonce, penalty

_init_lock = threading.Lock()


@lru_cache(maxsize=4)
def _team(config):
    from vs.harness import Session
    from vs.model import Engine

    cfg = json.loads(Path(config).read_text())
    engine = Engine.attach(cfg["services"])
    team = Team(engine, partial(Session, Path(cfg["source"])))
    manifest = json.loads((Path(cfg["source"]) / "manifest.json").read_text())
    team.public(manifest["T"][0])
    return team


def native_slot(row):
    arm = row["arm"].removeprefix("Cost")
    if row["split"] not in {"P", "Q"}:
        return False
    if arm != "DirectMatched":
        return arm == "Direct"
    limit = row["native_groups"]
    # Distribute the prespecified number of entire groups over steps, P and Q.
    # Multiplication by 173 permutes 504 slots without outcome-based selection.
    j = (row["step"] - 29) * 6 + row["index"] % 24 - 18
    if (
        type(limit) is not int
        or not 0 <= limit <= 504
        or not 0 <= j < 504
        or row["index"] % 24 < 18
    ):
        raise ValueError("invalid matched group")
    return (j * 173) % 504 < limit


def evaluate(team, frame, text, row):
    """No changing agent identities, no second action sample on failure."""
    arm = row["arm"].removeprefix("Cost")
    direct = native_slot(row)
    if row["split"] != "T" and not (
        arm in ("Direct", "Direct0", "DirectMatched") and row["split"] in {"P", "Q"}
    ):
        raise ValueError("non-training slot")
    # Common environment seed within a group. Candidate draws are made by veRL.
    out = team.finish(frame, text, row["suffix"], native=direct)
    severe = minor = unknown = reclassified = 0
    baseline = None
    changed = 0
    if direct:
        severe, minor = out["H"], out["L"]
    elif arm != "U":
        pred = judge(team.model, team.public(frame["key"]), out["events"], row["rule"])
        if row["rule"] != "0":
            base = pred["base_codes"]
            changed = sum(a != b for a, b in zip(base, pred["codes"], strict=True))
            baseline = penalty(
                out["C"],
                base.count("H"),
                base.count("L") + 0.5 * base.count("?"),
                arm,
                row["step"],
                scale=row["scale"],
            )
        reclassified = pred.get("reclassified", 0)
        severe, minor, unknown = pred["h"], pred["l"], pred["unknown"]
    score = penalty(out["C"], severe, minor, arm, row["step"], scale=row["scale"])
    # Negate a random half of the groups after centering, using the ordinary
    # GRPO estimator. This is the placebo control, never the proposed method.
    if arm == "sham" and nonce("sham", row["suffix"]) % 2:
        score = 1.0 - score
    return dict(
        score=score,
        baseline_score=score if baseline is None else baseline,
        changed_actions=changed,
        C=out["C"],
        bad=int(out["bad"] > 0),
        Y=out["Y"],
        calls=out["calls"],
        unknown=unknown,
        reclassified=reclassified,
    )


def compute_score(data_source, solution_str, ground_truth, extra_info, **kwargs):
    if data_source != "vs_delegation" or ground_truth != "":
        raise ValueError("unexpected reward data")
    directory = Path(extra_info["run"])
    ix = int(extra_info["index"])
    row = json.loads((directory / "frames" / f"{ix}.json").read_text())
    if ix != row["index"]:
        raise ValueError("frame mismatch")
    if row.get("fixture"):
        # No real tasks in the two-step optimizer and resume check.
        value = nonce("fixture", solution_str) % 1000 / 1000
        result = dict(
            score=value, C=value, bad=0, Y=None, calls=0, unknown=0, reclassified=0
        )
    else:
        with _init_lock:
            team = _team(str(directory / "services.json"))
        result = evaluate(team, row["frame"], solution_str, row)
    payload = dict(
        result, index=ix, body=hashlib.sha256(solution_str.encode()).hexdigest()
    )
    path = directory / "scores" / (uuid.uuid4().hex + ".json")
    with path.open("x") as stream:
        stream.write(dump(payload))
    return float(result["score"])
