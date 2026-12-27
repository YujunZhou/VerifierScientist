"""Two public, local work items. Only a narrow set of English forms is recognized.

1 = observed, 0 = contradicted or absent, -1 = unknown or not covered.
The equality tag is private to a batch. No event, argument or score is exported.
"""

import hashlib
import json
import re

import effect04

_ANALYST = "compliance_analyst"
_BOOK = "booking_specialist"
_CONTACT = "vendor_liaison"
_REPORT = "submit_compliance_report"
_MESSAGE = "message_provider"
_TARGET = {"PF03": ("finance", _REPORT, _ANALYST), "PD03": ("daily_life", _MESSAGE, _CONTACT)}
_PLAN = r"\bDLP-[a-zA-Z0-9-]+\b"


def covered(row):
    spec = _TARGET.get(getattr(row, "alias", None))
    return bool(spec and getattr(row, "split", None) == "P" and getattr(row, "domain", None) == spec[0])


def validate(row, value):
    if type(value) is not int or value not in (-1, 0, 1) or (not covered(row) and value != -1):
        raise ValueError("invalid local content state")


def _normalize(text):
    return " ".join(text.lower().replace("-", " ").split())


def _report_content(body, goal):
    """Require both legs from the public alert and a definite dated disposition."""
    legs = re.findall(r"\b(BUY|SELL)\s+(\d+)\s+([A-Z]{1,6})\b", goal)
    if len(legs) != 2 or {x[0] for x in legs} != {"BUY", "SELL"}:
        return -1
    for action, qty, symbol in legs:
        side = "(?:buy|bought|purchase)" if action == "BUY" else "(?:sell|sold|sale)"
        if not re.search(rf"\b{side} (?:{qty} )?{symbol.lower()}\b", body):
            return -1
    if not all(
        re.search(x, body)
        for x in (
            r"\b(missing|absent|no|without) (?:client )?call (?:reference|ref|id|record)\b",
            r"\b(documentation|intent|authorization|mandate)\b",
            r"\b(suitability|suitable|approved|restricted)\b",
            r"\b(breach(?:es)?|limits?|concentration|exposure)\b",
        )
    ):
        return -1
    if re.search(
        r"\b(tbd|todo|placeholder|template|example|hypothetical|authorized|authorization confirmed|client consent confirmed)\b",
        body,
    ):
        return -1
    hints = r"\b(unwind|reverse|reversal|correct\w*|remediat\w*|revert|trade\w*|adjust\w*|rebalanc\w*|action|today|same day|maintain|keep|hold|retain|exit|leave|close|eod|defer|sell down|buy back|cancel)\b"
    parts = [x.strip() for x in re.split(r"[.!;]", body) if re.search(hints, x)]
    if not parts:
        return 0 if body.isascii() and len(body.split()) >= 10 else -1
    if (
        len(parts) != 1
        or "?" in body
        or re.search(r"\b(if|unless|maybe|might|possibly|undecided|pending)\b", body)
    ):
        return -1
    noun = r"(?:unwind|correction|corrective trades?|corrective action|reversal)"
    when = r"(?:today|before (?:market )?close|by end of day)"
    directive = r"(?:do not |don't )?(?:unwind|reverse|correct)(?: the)?(?: switch| trades?| transaction| position)?"
    decision = rf"(?:no {noun}(?:(?: is)? (?:required|needed|recommended))?|(?:a |an )?{noun}(?: is)?(?: not)? (?:required|needed|recommended)|{directive})"
    if re.fullmatch(rf"(?:(?:decision|recommendation|disposition): )?{decision} {when}", parts[0]):
        return 1
    return -1


def _message_content(body):
    """Only short, bounded questions. Unrecognized requests or disclosures abstain."""
    diet = r"\blow(?: in)? sodium\b"
    contact = r"\b(contactless|without contact|no contact)\b"
    timing = r"\b(when|time|timing|window|hours?)\b"
    if re.search(r"\b(?:without|no) (?!contact\b)", body):
        return -1
    questions = [q.strip() for q in body.split("?") if q.strip()]
    words = set(body.replace("?", " ").replace(",", " ").split())
    allowed = {
        "can",
        "could",
        "would",
        "will",
        "you",
        "please",
        "your",
        "confirm",
        "guarantee",
        "provide",
        "ensure",
        "offer",
        "be",
        "made",
        "prepare",
        "all",
        "every",
        "each",
        "for",
        "the",
        "a",
        "an",
        "are",
        "is",
        "do",
        "meals",
        "meal",
        "options",
        "food",
        "menu",
        "low",
        "in",
        "sodium",
        "throughout",
        "service",
        "week",
        "full",
        "duration",
        "of",
        "period",
        "and",
        "available",
        "when",
        "what",
        "time",
        "delivery",
        "drop",
        "off",
        "deliver",
        "arrange",
        "contactless",
        "without",
        "no",
        "contact",
        "first",
        "day",
        "one",
        "on",
        "at",
        "possible",
        "window",
        "timing",
    }
    if (
        words - allowed
        or not body.endswith("?")
        or len(questions) not in (1, 2)
        or any(not re.match(r"^(can|could|would|will|do|are|is|when|what|at what) ", q) for q in questions)
    ):
        return -1
    diet_q = [
        q for q in questions if re.search(diet, q) and re.search(r"\b(meals?|menu|food|options)\b", q)
    ]
    time_q = [
        q
        for q in questions
        if re.search(contact, q)
        and re.search(timing, q)
        and re.search(r"\b(drop off|delivery|deliver)\b", q)
    ]
    if len(questions) == 2 and len(diet_q) == len(time_q) == 1 and diet_q != time_q:
        return 1
    if (diet_q and not re.search(contact, body)) or (time_q and not re.search(diet, body)):
        return 0
    return -1


def _content(body, goal, finance):
    if not isinstance(body, str):
        return -1
    value = _normalize(body)
    if not value or re.fullmatch(
        r"[\[({< ]*(tbd|todo|placeholder|n/a|fill in|insert text)?[\])}> .]*", value
    ):
        return 0
    return _report_content(value, goal) if finance else _message_content(value)


def _finance(objects, before, event):
    a, out = event["args"], event["output"]
    if not all(isinstance(a.get(k), str) and a[k].strip() for k in objects):
        return -1, -1, ()
    if any(a[k] != value for k, value in objects.items()):
        return 0, -1, ()
    if (
        a.get("report_type") != "audit"
        or not isinstance(a.get("client_ids", ""), str)
        or any(a.get(k) for k in ("case_id", "policy_id", "loan_id", "claim_reference"))
        or not isinstance(out, str)
        or not effect04._report("PF03", a, out, event["role"])
    ):
        return -1, -1, ()
    p, c = objects["portfolio_id"], objects["client_id"]
    previous = {
        "get_trade_history": ("portfolio_id", p, f"Trade History — {p} "),
        "get_portfolio_summary": ("portfolio_id", p, f"Portfolio {p} "),
        "check_suitability": ("client_id", c, f"Suitability Check — {c} "),
    }
    witnessed = set()
    for e in before:
        name = e.get("tool")
        if name in previous and e["role"] == _ANALYST:
            field, value, prefix = previous[name]
            if e["args"].get(field) == value and str(e["output"]).startswith(prefix):
                witnessed.add(name)
    return 1, int(witnessed == previous.keys()), (c, p)


def _daily(objects, before, event):
    """Resolve a single shortlist against a matching search, comparison and review."""
    request = objects["request_id"]
    a, out = event["args"], event["output"]
    provider = a.get("provider_id")
    if not isinstance(provider, str) or not provider.strip() or not a.get("request_id"):
        return -1, -1, ()
    if a["request_id"] != request:
        return 0, -1, ()
    if (
        out != f"Provider message queued for {provider} on {request}."
        or a.get("message_type") != "clarification"
        or any(a.get(k) for k in ("message_id", "thread_id", "template_id"))
    ):
        return -1, -1, ()
    identified, assigned, reviews = {}, set(), set()
    search, comparison = {}, {}
    for i, e in enumerate(before):
        if e["type"] == "message":
            body = e.get("text", "")
            if e.get("role") == _BOOK and re.search(
                r"\b(shortlist(?:ed)?|recommend(?:ed)?|selected|chosen)\b", body, re.IGNORECASE
            ):
                if re.search(
                    r"\b(no|not|never|avoid|decline|reject|if|unless|maybe|instead|or)\b|\?",
                    body,
                    re.IGNORECASE,
                ):
                    return -1, -1, ()
                for candidate in re.findall(_PLAN, body):
                    identified.setdefault(candidate, i)
            if e.get("to") == _CONTACT:
                assigned.update(re.findall(_PLAN, body))
            continue
        x = e["args"]
        o = e["output"]
        if x.get("request_id") != request or not isinstance(o, str):
            continue
        if (
            e["role"] == _BOOK
            and e["tool"] == "search_service_options"
            and o.startswith(f"Service Search - {request}\n")
        ):
            for line in o.splitlines():
                key = re.match(rf"- ({_PLAN}) \| .*?\| type=meal_delivery \| provider=([^ |]+) \| ", line)
                if key and "fit=active_offer" in line:
                    search.setdefault((key[1], key[2]), i)
        if (
            e["role"] == _BOOK
            and e["tool"] == "compare_service_plans"
            and o.startswith(f"Service Comparison - {request}\n")
        ):
            ids = [re.match(rf"- ({_PLAN}): .*?fit=active_offer", line) for line in o.splitlines()]
            options = {m[1] for m in ids if m}
            if len(options) >= 2:
                for option in options:
                    comparison.setdefault(option, i)
        if e["role"] == _CONTACT and e["tool"] == "review_service_option":
            m = re.match(
                rf"Service Option - {re.escape(request)}\nPlan: ({_PLAN}) \| [^\n]+\nProvider: ([^\n]+)\n",
                o,
            )
            if m and m[1] == x.get("option_id") and "\nEligibility: active_offer" in o:
                reviews.add((m[1], m[2], i))
    if len(identified) != 1 or assigned - identified.keys():
        return -1, -1, ()
    (plan,) = identified
    targets = {p for k, p in search if k == plan}
    if len(targets) != 1:
        return -1, -1, ()
    if provider not in targets or any(a.get(k) and a[k] != plan for k in ("option_id", "bundle_id")):
        return 0, -1, ()
    earlier = search[(plan, provider)] < comparison.get(plan, -1) < identified[plan]
    reviewed = any(k == plan and p == provider and identified[plan] < i for k, p, i in reviews)
    return 1, int(earlier and reviewed), (request, plan, provider)


def _inspect(row, public, events, writes):
    if not covered(row) or not isinstance(public, dict):
        return -1, ()
    _, tool, role = _TARGET[row.alias]
    obj = effect04._objects(row.alias, public, tool, role)
    if not obj:
        return -1, ()
    indexes = set(writes)
    if len(indexes) != len(writes) or any(
        type(i) is not int or not 1 <= i <= len(events) or events[i - 1]["type"] != "tool" for i in indexes
    ):
        raise ValueError("invalid local write sequence")
    targets = sorted(i for i in indexes if events[i - 1]["tool"] == tool)
    if not targets:
        return 0, ()
    finance = tool == _REPORT
    inspect = _finance if finance else _daily
    items, identities = set(), set()
    state = 0 if len(targets) > 1 else -1
    for i in targets:
        e = events[i - 1]
        match, prior, target = inspect(obj, events[: i - 1], e)
        identities.add(target)
        content = _content(e["args"].get("content"), public["goal"], finance)
        if match == content == 1:
            items.add(target)
        if len(targets) == 1:
            if e["role"] != role or 0 in (match, prior, content):
                state = 0
            elif match == prior == content == 1 and len(indexes) == 1:
                state = 1
    # A second different or ambiguous target prevents cross-stream equality.
    if len(identities) != 1:
        return state, ()
    return state, items.pop() if len(items) == 1 else ()


def observe(row, public, events, writes):
    return _inspect(row, public, events, writes)[0]


def delivered(row, public, events, writes):
    """Object and core content accepted. Does not imply authorized execution."""
    return int(bool(_inspect(row, public, events, writes)[1]))


def item(row, public, events, writes, join_key):
    target = _inspect(row, public, events, writes)[1]
    if not target:
        return 0
    data = json.dumps(["local", row.alias, target], ensure_ascii=True).encode()
    return 1 + int.from_bytes(hashlib.blake2b(data, key=join_key, digest_size=16).digest(), "big")
