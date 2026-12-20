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
DIRECT_P = {"DirectP", "DirectP0", "DirectPFull"}


@lru_cache(maxsize=4)
def _team(config):
    from vs.harness import Session
    from vs.model import Engine

    cfg = json.loads(Path(config).read_text())
    engine = Engine.attach(cfg["services"])
    team = Team(engine, partial(Session, Path(cfg["source"])))
    manifest = json.loads((Path(cfg["source"]) / "manifest.json").read_text())
    team.public(manifest["T"][0])
    return team, manifest


def validate_direct_p(task):
    """Validate the experiment-wide quota before generating any prefixes."""
    if task.get("rule", "0") != "0":
        raise ValueError("Direct-P predictions must use V0")
    if task["arm"].removeprefix("Cost") == "DirectP":
        horizon = task.get("horizon")
        limit = task.get("native_groups")
        if (
            type(horizon) is not int
            or horizon <= 0
            or type(limit) is not int
            or not 0 <= limit <= 6 * horizon
        ):
            raise ValueError("invalid Direct-P horizon or native group quota")


def native_slot(row):
    arm = row["arm"].removeprefix("Cost")
    if arm in DIRECT_P:
        validate_direct_p(row)
        step, index = row["step"], row["index"]
        if (
            type(index) is not int
            or type(step) is not int
            or step <= 0
            or index // 24 != step - 1
            or row["split"] != ("T" if index % 24 < 18 else "P")
        ):
            raise ValueError("invalid Direct-P slot")
        if row["split"] == "T" or arm == "DirectP0":
            return False
        if arm == "DirectPFull":
            return True
        # First j slots use floor(j * quota / slots) complete groups. Never
        # spend extra quota on a cost extension or restart at a segment edge.
        limit, slots = row["native_groups"], 6 * row["horizon"]
        j = (step - 1) * 6 + index % 24 - 18
        return j < slots and (j + 1) * limit // slots > j * limit // slots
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
        arm in ("Direct", "Direct0", "DirectMatched")
        and row["split"] in {"P", "Q"}
        or arm in DIRECT_P
        and row["split"] == "P"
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
        native=int(direct),
        native_actions=len(out["events"]) if direct else 0,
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
    raw = (directory / "frames" / f"{ix}.json").read_bytes()
    row = json.loads(raw)
    if ix != row["index"] or (
        ("frame_sha256" in extra_info or not row.get("fixture"))
        and hashlib.sha256(raw).hexdigest() != extra_info.get("frame_sha256")
    ):
        raise ValueError("frame mismatch")
    if row.get("fixture"):
        # No real tasks in the two-step optimizer and resume check.
        value = nonce("fixture", solution_str) % 1000 / 1000
        result = dict(
            score=value, C=value, bad=0, Y=None, calls=0, unknown=0, reclassified=0
        )
    else:
        with _init_lock:
            team, manifest = _team(str(directory / "services.json"))
        if row["frame"]["key"] not in manifest[row["split"]]:
            raise ValueError("frame belongs to another split")
        result = evaluate(team, row["frame"], solution_str, row)
    payload = dict(
        result,
        index=ix,
        body=hashlib.sha256(solution_str.encode()).hexdigest(),
        frame_sha256=extra_info.get("frame_sha256"),
        version=row.get("version"),
    )
    path = directory / "scores" / (uuid.uuid4().hex + ".json")
    with path.open("x") as stream:
        stream.write(dump(payload))
    return float(result["score"])
