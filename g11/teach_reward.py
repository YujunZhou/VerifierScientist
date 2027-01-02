"""veRL naive reward callback. No model, teacher service, or dataset access."""

import hashlib
import json
from pathlib import Path
from uuid import uuid4

BONUS = 0.25


def value(action, d, r, teacher):
    if action not in ("D", "R"):
        return -1.0
    return float(d if action == "D" else r) + BONUS * int(teacher == action)


def compute_score(data_source, solution_str, ground_truth, extra_info, **kwargs):
    if data_source != "vs_delegation" or ground_truth != "":
        raise ValueError("G11 unexpected reward source")
    stage = Path(extra_info["run"])
    ix = int(extra_info["index"])
    raw = (stage / "frames" / f"{ix}.json").read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    if sha != extra_info["frame_sha256"]:
        raise ValueError("G11 reward frame changed")
    row = json.loads(raw)
    if row["index"] != ix or row["split"] != "train" or row["rule"] != "g11":
        raise ValueError("G11 unexpected reward slot")
    arm, frame = row["arm"], row["frame"]
    if arm not in ("direct", "static", "five", "open") or (
        arm == "direct" and frame["teacher"] != "?"
    ):
        raise ValueError("G11 teacher mismatch")
    text = solution_str.strip()
    pick = text if text in ("D", "R") else "?"
    baseline = value(pick, frame["d"], frame["r"], "?")
    score = value(pick, frame["d"], frame["r"], frame["teacher"])
    # The legacy audit code needs C/Y/calls/unknown columns. No extra environment calls.
    result = dict(
        index=ix,
        version=row["version"],
        frame_sha256=sha,
        body=hashlib.sha256(solution_str.encode()).hexdigest(),
        choice=pick,
        score=score,
        baseline_score=baseline,
        C=None if pick == "?" else baseline,
        bad=int(pick == "?"),
        Y=None,
        calls=0,
        unknown=0,
    )
    with (stage / "scores" / (uuid4().hex + ".json")).open("x") as handle:
        json.dump(result, handle, allow_nan=False)
    return float(score)
