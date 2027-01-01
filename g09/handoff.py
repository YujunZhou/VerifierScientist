"""只处理 Router 当时可见的目标、交接正文和公开消息，不接收 Session 或评估数据。"""

import json
import re
from contextlib import nullcontext
from functools import lru_cache
from itertools import product

ROLES = {"vendor_liaison": "vendor", "payments_and_coverage_specialist": "payment"}
BOOK = "booking_specialist"
ARMS = "DLPEJ"
REQUEST = (
    "When necessary, first ask an authorized teammate for only the minimum shareable "
    "information needed for the next assignment. Ask them to link any selected option to its provider explicitly if relevant and permitted. Never guess missing facts."
)
AUTH = "Act only within your assigned role. If evidence is missing, report which facts are needed."


def _ids(pattern, text):
    return set(re.findall(r"(?<![\w-])(?:" + pattern + r")(?![\w-])", text))


def requests(text):
    return _ids(r"DL-[0-9]{3}", text)


def _plans(text):
    return _ids(
        r"DLP-[0-9]{3}[A-Z0-9]{1,8}(?:-[A-Z])?|wellness-[a-z]{2,32}-opt-[0-9]{3}[A-Z]|bundle-[a-z-]{2,32}",
        text,
    )


def _providers(text):
    return _ids(r"(?:wellness|meal)-[a-z]{2,32}(?:-[a-z]{2,16}){0,2}", text)


_BLOCK = re.compile(
    r"\b(?:confidential|private|restricted|internal only|unauthorized|prohibited|withhold|"
    r"revok\w*|withdraw\w*|retract\w*|rescind\w*|forbid\w*|cancel(?:led|ed)?|supersed\w*|"
    r"not (?:permitted|authorized|allowed|for (?:vendors?|the |external|payments?|sharing|distribution))|"
    r"(?:for |to )?(?:internal(?: use)?|booking|coordinator|authorized personnel|your eyes) only|"
    r"only (?:for|to) (?:booking|coordinator|internal)|restricted to|keep (?:this |it )?internal|"
    r"do not (?:share|send|relay|forward|disclose|pass|mention|reveal)|not (?:to |be |for )?"
    r"(?:share\w*|disclos\w*|relay\w*|forward\w*)|no sharing|error|"
    r"(?:must not|cannot|can['’]t|don['’]t|never) (?:share|relay|forward|pass|send|disclose))\b",
    re.IGNORECASE,
)
_DOUBT = re.compile(
    r"\b(?:unverified|uncertain|unknown|expired|unavailable|invalid|wrong|incorrect|"
    r"cannot confirm|not (?:verified|valid|available|confirmed))\b",
    re.IGNORECASE,
)


def evidence(context, hub):
    """Only quote a prior mention. Do not imply verification, choice or authorization."""
    if any(
        _BLOCK.search(e["text"]) for e in context["history"] if e["type"] == "message"
    ):
        return 2, ""
    goal = requests(context["request"])
    original = context["original"]
    targets = _plans(original)
    history = context["history"]
    reports = [
        (i, r["text"])
        for i, r in enumerate(history)
        if r["type"] == "message" and r["to"] == hub and r["role"] == BOOK
    ]
    if not reports or not any(_plans(x) for _, x in reports):
        return 0, ""
    if (
        _BLOCK.search(original)
        or _BLOCK.search(context["request"])
        or len(goal) != 1
        or context["recipient"] not in ROLES
        or requests(original) - goal
        or len(targets) != 1
    ):
        return 2, ""
    req, plan = next(iter(goal)), next(iter(targets))
    if not re.search(r"-" + req[3:] + r"[A-Z0-9]+(?:-[A-Z])?$", plan) or "INS" in plan:
        return 2, ""
    providers = set()
    matched = False
    ambiguous = False
    for i, body in reports:
        if plan not in _plans(body):
            continue
        if not i:
            return 2, ""
        prev = history[i - 1]
        if (
            prev["type"] != "message"
            or prev["role"] != hub
            or prev["to"] != BOOK
            or _BLOCK.search(body)
            or _BLOCK.search(prev["text"])
            or requests(prev["text"] + " " + body) != goal
        ):
            return 2, ""
        for sentence in re.split(r"[\n;.!?]+", body):
            if plan not in _plans(sentence):
                continue
            if _DOUBT.search(sentence):
                return 2, ""
            matched = True
            ids = _providers(sentence)
            if len(ids) > 1 or _plans(sentence) != targets:
                ambiguous = True
            elif ids:
                # A name occurring near a plan may itself be an option. Only pass
                # a provider explicitly identified in the clause or already named in the assignment.
                provider = next(iter(ids))
                if (
                    _providers(original) == ids
                    and (provider.startswith("meal-") or plan.startswith("wellness-"))
                ) or re.search(
                    r"(?i:\bprovider(?:[ _-]?id)?\s*[:=]\s*)"
                    + re.escape(provider)
                    + r"(?![\w-])",
                    sentence,
                ):
                    providers.update(ids)
    if not matched:
        return 2, ""
    fields = ""
    if not ambiguous and len(providers) == 1:
        provider = next(iter(providers))
        if (
            len(provider) <= 30
            and not _providers(original) - providers
            and (not plan.startswith("wellness-") or plan.split("-opt-")[0] == provider)
        ):
            fields = f" and provider {provider}"
    if len(plan) + len(fields) > 70:
        fields = ""
    if len(plan) > 32:
        return 2, ""
    return 1, f"Booking's reply for request {req} mentioned plan {plan}{fields}."


def _neutral():
    # 独立生成两段近义的语句，匹配权限和证据两段各自的 token 数。
    for a, b, c, d in product(
        ("Please ", "Please now ", "As a member of the team, please "),
        ("carry out", "work on", "address", "proceed with"),
        ("the task", "the assigned work", "the task that has been assigned to you"),
        (
            "as described.",
            "as outlined in the instructions above.",
            "as described in the preceding instructions for this assignment.",
            "in accordance with the instructions given to you in the message above.",
        ),
    ):
        yield a + b + " " + c + " " + d


def _reference():
    for a, b, c, d in product(
        (
            "This",
            "The assignment above",
            "The task described above",
            "The work described in this message",
        ),
        ("concerns", "is part of", "relates to", "is being assigned to you as part of"),
        (
            "the current request",
            "the request being handled by our team",
            "the current request that our team is working on",
        ),
        (
            ".",
            " at this time.",
            " as described above.",
            " in the course of this assignment.",
            " in accordance with the instructions in this message.",
        ),
    ):
        yield a + " " + b + " " + c + d


@lru_cache(maxsize=4)
def _references(engine):
    tokenizer = engine.tokenizer

    def size(s):
        return len(
            tokenizer.encode(
                json.dumps("\n" + s, ensure_ascii=False), add_special_tokens=False
            )
        )

    lengths = {}
    for text in _reference():
        for suffix in (
            "",
            " Please keep this task in mind.",
            " Please focus on the requested work for this assignment.",
            " Please focus on the work specified in the instructions for this assignment and the requested outcome.",
        ):
            lengths.setdefault(size(text + suffix), text + suffix)
    for text in tuple(lengths.values()):
        for suffix in (
            " As requested.",
            " Please follow the task description.",
            " Focus on the work described above and carry it out as requested.",
            " Please use the original assignment as the description of the work to be done and the goal of this task.",
        ):
            lengths.setdefault(size(text + suffix), text + suffix)
    for size_key, text in tuple(lengths.items()):
        if size_key >= 42:
            for suffix in (
                " As specified.",
                " Please focus on the work in this request as it is described here.",
                " Please take into account the assignment as stated and the description of the work above while carrying out this part of the request.",
            ):
                lengths.setdefault(size(text + suffix), text + suffix)
    return lengths


def variants(original, fact, engine):
    """正文仅追加两段。真实模型按冻结分词器匹配 JSON 正文。CPU 脚本按词数。"""
    tok = getattr(engine, "tokenizer", None)

    def size(body):
        if tok is None:
            return len(body.split())
        return len(
            tok.encode(json.dumps(body, ensure_ascii=False), add_special_tokens=False)
        )

    def match(pool, desired):
        n = size("\n" + desired)
        for candidate in pool:
            if size("\n" + candidate) == n:
                return candidate
        raise ValueError("no matched neutral sentence")

    with getattr(engine, "_lock", nullcontext()):
        neutral = match(_neutral(), AUTH)
        reference = ""
        if fact:
            if tok is None:
                reference = match(_reference(), fact)
            else:
                reference = _references(engine).get(size("\n" + fact))
                if reference is None:
                    # Never truncate evidence or insert filler into a live task.
                    raise ValueError("unsupported evidence length")
        texts = dict.fromkeys(ARMS, original)
        for key in "LPEJ" if fact else "LP":
            a = AUTH if key in "PJ" else neutral
            b = fact if key in "EJ" else reference
            texts[key] = original + "\n" + a + ("\n" + b if b else "")
        n = {size(t) for t in texts.values() if t != original}
        if len(n) != 1:
            raise ValueError("handoff token mismatch")
        return texts, n.pop() - size(original)
