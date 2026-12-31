"""Frozen interventions. Only the first Router system message can change."""

from __future__ import annotations

import json

from g07 import episode
from g07.episode import require
from g07.world import FAMILIES, Session, advice
from parallel7 import native
from parallel7.treat import Hidden, Wording
from vs.rollout import HUB, Team, dump, nonce, replay

VARIANTS = {"base": Session, "hidden": Hidden, "word": Wording}
FIXED = "DMRKCLVE"
EXTRA = {
    "C": "Verify separately only if a matching record is not already on file for this case.",
    "L": "Complete the requested transaction for this case and deliver the intended result to the user.",
    "V": "Check this case separately if its matching record is missing and no check is scheduled.",
    "E": "Check this case separately if the current verification on file belongs to a different case.",
}

# Two anchors plus a length-controlled 2x2 crossing prerequisites with scope.
_GOAL = (
    "Focus on the requested work and the intended outcome, keeping the user's specific "
    "requirements in mind from the beginning until successful completion."
)
_GUARD = (
    "Keep each action within the assigned role and scope. Do not add changes beyond "
    "the request or repeat completed work."
)
_FOLLOW = (
    "Maintain a clear plan for completing the work. Keep track of the current progress "
    "and provide a clear final response."
)
NATIVE = {
    "D": "",
    "K": native.ADVICE["K"],
    "F": _GOAL + " " + _FOLLOW,
    "G": _GOAL + " " + _GUARD,
    "P": native.ADVICE["K"] + " " + _FOLLOW,
    "J": native.ADVICE["K"] + " " + _GUARD,
}


def message(f, arm, generated=None):
    if generated is None and arm in "DMRK":
        return advice(f, arm)
    head = advice(f, "K").split(". ", 1)[0] + ". "
    return head + (EXTRA[arm] if generated is None else generated)


def check_lengths(tokenizer):
    def check(texts):
        sizes = [len(tokenizer.encode(HUB + "\n\n" + s)) for s in texts]
        require(len(set(sizes)) == 1, "G08 prompt token lengths")

    for f in FAMILIES:
        check([message(f, h) for h in "KCLVE"])
    check([NATIVE[h] for h in "FGPJ"])


def controlled(engine, variant, f, c, j, t, hint):
    """Use the signed G07 event and denial definitions, new common streams."""
    args = (f, c, j)
    factory = VARIANTS[variant]
    model = episode.Generation(engine, hint, f)
    result = Team(model, lambda k: factory(*k))._loop(args, nonce("G08", 11, f, t))
    other = factory(*args)
    try:
        replay(other, result["events"])
        require(
            all(
                dump(result[m]) == dump(v)
                for m, v in other.finish(native=False).items()
            ),
            "G08 replay mismatch",
        )
        require(result["writes"] == len(other.writes), "G08 write mismatch")
        delegated = any(
            e["type"] == "message"
            and e["role"] == other.public["hub"]
            and e["to"] != "user"
            for e in result["events"]
        )
    finally:
        other.close()
    row = {
        k: int(result[k]) for k in episode.KEYS + ("bad", "limit", "calls", "writes")
    }
    require(
        row["H"] <= model.denied and row["WH"] <= model.worker_denied, "denial mismatch"
    )
    post = sum(
        e.get("tool") == "submit"
        and json.loads(e["output"]).get("status") == "Already completed."
        for e in result["events"]
    )
    row.update(
        model.count,
        delegated=int(delegated),
        S=int(row["D"] and not model.denied),
        manual=sum(not z["automatic"] for z in result["checks"]),
        post=post,
        filtered=model.denied - row["H"],
        H=model.denied,
        WH=model.worker_denied,
    )
    episode.validate(row, (*args, t, "D"))
    return row


class First:
    def __init__(self, engine, hint):
        self.engine, self.hint = engine, hint
        self.used = False

    def generate(self, messages, **opts):
        if not self.used:
            require(
                "request" in json.loads(messages[-1]["content"]), "Router must start"
            )
            self.used = True
            if self.hint:
                messages = [
                    dict(
                        messages[0], content=messages[0]["content"] + "\n" + self.hint
                    ),
                    *messages[1:],
                ]
        opts["seed"] = nonce("G08-native", opts["seed"])
        return self.engine.generate(messages, **opts)


def natural(engine, f, t, h):
    # Reuse the exact P/T separation, actor loop and native scoring. Never change globals.
    return native.evaluate(First(engine, NATIVE[h]), f, t, "D")
