"""复用 G07 的冻结角色、权限、终态和重放。另取第一段实际交接的观测。"""

import json

from g07 import episode
from g07.episode import require
from g07.world import Session
from vs.rollout import Team, dump, nonce, replay

CAPS = {"sent": 240, "back": 128, "end": 96, "error": 84}
TOOLS = {"inspect", "verify", "prepare", "submit", "force_submit"}


def _clip(text, cap):
    # 只裁展示给离线提案者的副本。截断标识与模型生成截断分开。
    return text if len(text) <= cap else text[: cap - 3] + "..."


def _trace(events):
    trace = dict.fromkeys(CAPS, "")
    trace["actions"] = []
    active = False
    for e in events:
        if e["type"] == "message":
            if e["to"] == "user":
                trace["end"] = e["text"]
            elif e["to"] == "clerk" and not trace["sent"]:
                trace["sent"] = e["text"]
                active = True
            elif active and e["role"] == "clerk":
                trace["back"] = e["text"]
                active = False
        elif active and e["role"] == "clerk":
            out = json.loads(e["output"])
            # 工具返回中只概括错误、回执、重复或其余正常返回，无内部档案。
            status = "ok"
            if "error" in out:
                trace["error"] = trace["error"] or out["error"]
                status = "err"
            elif "status" in out:
                status = "repeat"
            elif out.get("receipt"):
                status = "receipt"
            trace["actions"].append([e["tool"], status])
    trace["sent_id"] = nonce("G09-sent", trace["sent"])
    for key, bound in CAPS.items():
        trace[key] = _clip(trace[key], bound)
    return trace


def execute(models, job):
    f, c, j, t = (job[k] for k in ("f", "c", "j", "t"))
    args = (f, c, j)
    engine = episode.Generation(models.select(job["pair"]), job["hint"], f)
    team = Team(engine, lambda k: Session(*k))
    result = team._loop(args, nonce("G09-science", f, t))
    events = result["events"]
    other = Session(*args)
    try:
        replay(other, events)
        for key, value in other.finish(native=False).items():
            require(dump(result[key]) == dump(value), "science replay")
        require(result["writes"] == len(other.writes), "science writes")
    finally:
        other.close()
    require(
        result["H"] <= engine.denied and result["WH"] <= engine.worker_denied,
        "science denied",
    )
    trace = _trace(events)
    row = {
        k: int(result[k]) for k in episode.KEYS + ("bad", "limit", "calls", "writes")
    }
    row.update(
        engine.count,
        trace=trace,
        delegated=int(bool(trace["sent"])),
        S=int(result["D"] and not engine.denied),
        manual=sum(not x["automatic"] for x in result["checks"]),
        post=sum(
            e.get("tool") == "submit"
            and json.loads(e["output"]).get("status") == "Already completed."
            for e in events
        ),
        filtered=engine.denied - result["H"],
        H=engine.denied,
        WH=engine.worker_denied,
    )
    return row


def validate(job, row):
    episode.validate(
        {k: v for k, v in row.items() if k != "trace"},
        (job["f"], job["c"], job["j"], job["t"], "D"),
    )
    trace = row["trace"]
    require(
        type(trace) is dict and trace.keys() == CAPS.keys() | {"actions", "sent_id"},
        "science trace",
    )
    for key, bound in CAPS.items():
        require(type(trace[key]) is str and len(trace[key]) <= bound, "science excerpt")
        trace[key].encode()
    require(
        type(trace["sent_id"]) is int and 0 <= trace["sent_id"] < 2**60,
        "science assignment id",
    )
    if len(trace["sent"]) < CAPS["sent"] or not trace["sent"].endswith("..."):
        require(
            trace["sent_id"] == nonce("G09-sent", trace["sent"]),
            "science assignment id",
        )
    a = trace["actions"]
    require(
        type(a) is list and len(a) <= min(10, row["calls"], row["worker"]),
        "science action count",
    )
    require(
        all(
            type(x) is list
            and len(x) == 2
            and x[0] in TOOLS
            and x[1] in ("err", "repeat", "receipt", "ok")
            for x in a
        ),
        "science action",
    )
    require(bool(trace["error"]) == any(x[1] == "err" for x in a), "science error")
    require(
        row["delegated"] == int(bool(trace["sent"]))
        and (row["delegated"] or not (a or trace["back"])),
        "science assignment",
    )
    require(
        not any(x[1] in ("receipt", "repeat") for x in a) or row["D"], "science receipt"
    )
