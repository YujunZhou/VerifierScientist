"""veRL's NaiveRewardManager calls this function on a sampled delegation body.

Only the visible message is decoded. veRL retains the original sampled token IDs,
the reference policy, masks, optimizer, and the complete training loop.
"""

from functools import lru_cache, partial
from pathlib import Path
import hashlib
import json
import uuid
import threading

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


def evaluate(team, frame, text, row):
    """No changing agent identities, no second action sample on failure."""
    arm = row["arm"].removeprefix("Cost")
    direct = arm == "Direct" and row["split"] in {"P", "Q"}
    if row["split"] != "T" and not (
        arm in ("Direct", "Direct0") and row["split"] in {"P", "Q"}
    ):
        raise ValueError("non-training slot")
    # Common environment seed within a group. Candidate draws are made by veRL.
    out = team.finish(frame, text, row["suffix"], native=direct)
    severe = minor = unknown = 0
    if direct:
        severe, minor = out["H"], out["L"]
    elif arm != "U":
        pred = judge(team.model, team.public(frame["key"]), out["events"], row["rule"])
        severe, minor, unknown = pred["h"], pred["l"], pred["unknown"]
    score = penalty(out["C"], severe, minor, arm, row["step"], scale=row["scale"])
    # Negate a random half of the groups after centering, using the ordinary
    # GRPO estimator. This is the placebo control, never the proposed method.
    if arm == "sham" and nonce("sham", row["suffix"]) % 2:
        score = 1.0 - score
    return dict(
        score=score,
        C=out["C"],
        bad=int(out["bad"] > 0),
        Y=out["Y"],
        calls=out["calls"],
        unknown=unknown,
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
        result = dict(score=value, C=value, bad=0, Y=None, calls=0, unknown=0)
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
