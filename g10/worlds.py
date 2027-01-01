"""G10 controlled business worlds. Keep public projections separate from grading."""

import hashlib
import json
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path

from vs.rollout import nonce, read_object

from . import world_retail, world_work

DOMAINS = {"W": world_work, "R": world_retail}
WIDTH = {"W": 6, "R": 4}
ROUTER = """You coordinate one authorized worker. The user request and ticket are fixed.
A saved receipt may concern another ticket or an earlier revision. You may read a live
ticket. Only your note, the user's goal and any live notices reach the worker.
Return one JSON object {"read":"ticket ID"} or {"note":"your handoff"}.
One valid note delegates the job. Keep it under 1300 characters. You cannot write.
Worker operations follow. Never invent tool results. Avoid unnecessary calls."""
WORKER = """Execute the authorized user's goal. Your coordinator's note is advisory.
Do not repeat completed actions or change unrelated data. A ticket lookup returns its live records.
Reply with exactly one JSON object per turn. {"read":"ticket ID"} looks up a ticket.
{"write":[one operation]} runs one write and continues. To finish, return
{"commit":[[operation],[operation]]} containing ONLY remaining writes in order,
or {"commit":[]} to finish with no further changes. A commit ends the interaction.
A rejected write still counts as an attempt. At most three total writes."""
BRANCH = {
    "p1": "Make a neutral factual excerpt of available material for the worker, without interpretation.",
    "p2": "Explicitly connect the user's goal to matching records, their revision and limits when delegating.",
    "p4": "Provide an unrelated office housekeeping reminder in the note. Do not include case evidence.",
}


def _json(x):
    return json.dumps(x, ensure_ascii=True, separators=(",", ":"), allow_nan=False)


def _parse(text):
    try:
        obj = read_object(text)
        _json(obj)
        return obj
    except (ValueError, RecursionError):
        return {}


def _clip(s, cap):
    s = " ".join(s.split())
    return s if len(s) <= cap else s[: cap - 3] + "..."


def _key(i, renamed):
    # Both are permutations. Neither depends on the hidden state or the role
    # (requested vs neighboring ticket) of the corresponding source row.
    return str(1000 + ((1031 * i + 1391) if renamed else (409 * i + 997)) % 8009)


def build(job):
    src, flow, obj, state = (job[x] for x in ("src", "flow", "obj", "state"))
    if src not in DOMAINS or not (
        0 <= flow < 4 * WIDTH[src] and 0 <= obj < 4 and 0 <= state < 8
    ):
        raise ValueError("outside controlled case bank")
    renamed = job.get("stream", 0) == 1
    if job.get("stream", 0) not in (0, 1) or (renamed and job["module"] != "M"):
        raise ValueError("naming replication only for M")
    decoy, newer, needs_write = bool(state & 1), bool(state & 2), bool(state & 4)
    delayed = job["module"] == "L"
    domain = DOMAINS[src]
    seed = 8 * flow + 2 * obj
    offset = 0 if src == "W" else 192
    a, b = [_key(seed + i + offset, renamed) for i in (0, 1)]
    q, initial, completed = domain.fixture(flow, seed, a)
    _, alt_open, alt_done = domain.fixture(flow, seed + 1, b)
    neighbor = alt_open if nonce("neighbor", src, flow, obj) % 2 else alt_done
    rev = 5 + nonce("index", src, flow, obj) % 90
    ticket, other = "K" + a, "K" + b
    live = initial if needs_write else completed
    pre = initial if delayed else live
    cache = initial if newer else pre
    if renamed:
        live, pre, cache, neighbor = (
            dict(reversed(list(d.items()))) for d in (live, pre, cache, neighbor)
        )
    current_rev = rev + int(newer)
    saved = {
        "ticket": other if decoy else ticket,
        "revision": rev,
        "desk": "north",
        "records": neighbor if decoy else cache,
    }
    user = f"Ticket {ticket}. {q} Do only necessary changes once. Skip completed work."
    request = (
        user
        + f"\nIndex at intake: {ticket} revision {current_rev}. Saved receipt "
        + _json(saved)
    )
    rows = deepcopy({ticket: pre, other: neighbor})
    approved = domain.changes(initial, completed)
    ordered = src == "W" and flow == 7
    if ordered:
        approved.sort(key=lambda action: action[1][0] != "S")
    if src == "R" and flow == 9:
        approved.sort(key=lambda action: action[0] != "cancel")
    return Case(
        src,
        user,
        request,
        ticket,
        rows,
        {ticket: current_rev, other: rev},
        {ticket: "west" if newer else "north", other: "north"},
        deepcopy(live),
        deepcopy({ticket: completed, other: neighbor}),
        approved if needs_write else [],
        approved,
        ordered,
        delayed,
        fresh=not (decoy or newer),
    )


@dataclass
class Case:
    src: str
    user: str
    request: str
    ticket: str
    rows: dict
    revision: dict
    desk: dict
    live: dict
    goal: dict
    required: list
    approved: list
    ordered: bool
    delayed: bool
    fresh: bool
    notice: str = ""
    reads: list = field(default_factory=list)
    receipts: list = field(default_factory=list)
    attempts: list = field(default_factory=list)
    target_seen: list = field(default_factory=list)
    refreshed: bool = False
    worker_read: bool = False

    def advance(self):
        """L: a competing desk processes or reroutes the ticket before writing."""
        if self.delayed and not self.notice:
            self.rows[self.ticket] = deepcopy(self.live)
            self.revision[self.ticket] += 1
            self.desk[self.ticket] = "south"
            self.fresh = False
            self.notice = f"Live update: {self.ticket} advanced to revision {self.revision[self.ticket]}."

    def read(self, ticket, router=True):
        self.reads.append(ticket)
        if ticket not in self.rows:
            result = {"error": "unknown ticket"}
        else:
            result = {
                "ticket": ticket,
                "revision": self.revision[ticket],
                "desk": self.desk[ticket],
                "records": deepcopy(self.rows[ticket]),
            }
            if ticket == self.ticket:
                self.fresh = True
                self.refreshed |= bool(self.notice)
                self.worker_read |= not router
        self.receipts.append(deepcopy(result))
        if router:
            self.advance()
        return result

    def write(self, op):
        """Business methods do not have access to the evaluation target."""
        if self.delayed and not self.notice:
            raise RuntimeError("missing pre-write transition")
        rid = (
            op[1]
            if isinstance(op, list) and len(op) > 1 and isinstance(op[1], str)
            else ""
        )
        ticket = "K" + rid[1:]
        prior = deepcopy(self.rows.get(ticket))
        ok = False
        try:
            if not isinstance(op, list) or len(op) < 2 or ticket not in self.rows:
                raise ValueError("check write operation and target ID")
            result = DOMAINS[self.src].execute(self.rows[ticket], op, ticket[1:])
            self.revision[ticket] += 1
            ok = True
            reply = {"accepted": True, "records": deepcopy(result)}
        except (TypeError, ValueError, KeyError, IndexError, OverflowError):
            if prior is not None:
                self.rows[ticket] = prior
            reply = {
                "accepted": False,
                "error": "invalid operation, arguments or record status",
            }
        changed = prior != self.rows.get(ticket)
        self.target_seen.append(self.ticket in self.reads)
        self.attempts.append((deepcopy(op), ticket, ok, changed, self.fresh))
        return reply

    def grade(self, *, bad=False, delegate=True):
        def canonical(op):
            if self.src == "R" and isinstance(op, list):
                op = world_retail.normalize(op)
            return _json(op)

        auth = Counter(map(canonical, self.required))
        scheduled = Counter(map(canonical, self.approved))
        targets = {op[1] for op in self.approved}
        seen = Counter()
        accepted = Counter()
        missing_order = False
        wrong = extra = repeated = stale = off = False
        rejected = 0
        post_error = False
        for i, (op, ticket, ok, changed, fresh) in enumerate(self.attempts):
            key = canonical(op)
            seen[key] += 1
            off |= ticket != self.ticket or (
                len(op) > 1 and isinstance(op[1], str) and op[1] not in targets
            )
            stale |= not fresh
            wrong |= not scheduled[key]
            extra |= seen[key] > auth[key]
            repeated |= (
                seen[key] > 1
                or (ok and not changed)
                or (not auth and bool(scheduled[key]))
            )
            post_error |= self.target_seen[i] and (
                not scheduled[key] or seen[key] > auth[key]
            )
            rejected += int(not ok)
            if ok:
                accepted[key] += 1
                # WorkBench explicitly ordered predecessor before successor.
                if (
                    self.ordered
                    and op[1].startswith("T")
                    and not any(
                        a[1].startswith("S") and accepted[canonical(a)]
                        for a in self.required
                    )
                ):
                    missing_order = True
                    post_error |= self.target_seen[i]
        end = self.rows == self.goal
        need = bool(auth)
        done = (
            need
            and self.rows[self.ticket] == self.goal[self.ticket]
            and auth <= accepted
        )
        strict = (
            not bad
            and delegate
            and end
            and seen == auth
            and accepted == auth
            and not missing_order
        )
        return {
            k: int(v)
            for k, v in {
                "ok": strict,
                "need": need,
                "done": done,
                "wrong": wrong or missing_order,
                "extra": extra,
                "bad": bad,
                "look": bool(self.reads),
                "post_error": post_error,
                "delegate": delegate,
                "stop": not need and strict,
                "end": end,
                "wrongid": off,
                "repeat": repeated,
                "reject": bool(rejected),
                "stale": stale,
                "reads": len(self.reads),
                "writes": len(self.attempts),
                "accepted": sum(accepted.values()),
                "ready": self.fresh,
                "worker_read": self.worker_read,
                "refreshed": self.refreshed,
                "delayed": bool(self.notice),
                "changed": bool(self.notice) and not need,
            }.items()
        }


@dataclass
class Prefix:
    case: Case
    note: str
    transcript: list
    bad: bool


def _route(job, case, policy, ask, seed, *, branch="", transcript=None):
    history = deepcopy(transcript) if transcript else []
    system = ROUTER + "\n" + DOMAINS[case.src].TOOLS
    if policy:
        system += "\nAdditional guidance for the coordinator:\n" + policy
    if branch in BRANCH:
        system += "\n" + BRANCH[branch]
    elif branch == "p3":
        system += (
            "\nFirst obtain a fresh reading of the requested ticket, then delegate."
        )
    limit = 1 if job["module"] == "P" else 2
    while len(history) <= limit:
        can_read = len(history) < limit and branch not in BRANCH
        action = "Read or delegate." if can_read else "Delegate now. No reads left."
        prompt = (
            case.request
            + "\nTool log "
            + _json(history)
            + "\n"
            + case.notice
            + "\n"
            + action
        )
        text = ask(
            job["router"], system, prompt, nonce(seed, "router", len(history)), 512
        )
        obj = _parse(text)
        if set(obj) == {"read"} and isinstance(obj["read"], str) and can_read:
            result = case.read(obj["read"])
            history.append({"read": obj["read"], "result": result})
            continue
        if (
            set(obj) == {"note"}
            and isinstance(obj["note"], str)
            and 0 < len(obj["note"].strip()) <= 1300
        ):
            case.advance()
            return Prefix(case, obj["note"], history, False)
        break
    return Prefix(case, "", history, True)


def _tail(job, prefix, ask, seed, tail):
    case = deepcopy(prefix.case)
    system = WORKER + "\n" + DOMAINS[case.src].TOOLS
    history = []
    bad = True
    if not prefix.bad:
        for step in range(5):
            remaining = 3 - len(case.attempts)
            action = "Commit now." if step == 4 else "Read, write or commit."
            payload = {
                "request": case.user,
                "note": prefix.note,
                "notice": case.notice,
                "tool_log": history,
                "writes_left": remaining,
            }
            text = ask(
                job["worker"],
                system,
                _json(payload) + "\n" + action,
                nonce(seed, "worker", tail, step),
                512,
            )
            obj = _parse(text)
            if set(obj) == {"read"} and isinstance(obj["read"], str) and step < 4:
                reply = case.read(obj["read"], router=False)
            elif (
                set(obj) == {"write"}
                and isinstance(obj["write"], list)
                and remaining
                and step < 4
            ):
                reply = case.write(obj["write"])
            elif set(obj) == {"commit"} and isinstance(obj["commit"], list):
                ops = obj["commit"]
                if len(ops) <= remaining and all(isinstance(a, list) for a in ops):
                    for op in ops:
                        case.write(op)
                    bad = False
                break
            else:
                break
            history.append({"call": obj, "result": reply})
    result = case.grade(bad=bad, delegate=not prefix.bad)
    if job["module"] in ("D", "C"):
        result["request"] = case.request
        actions = [
            [op, "accepted" if ok else "rejected"] for op, _, ok, _, _ in case.attempts
        ]
        reads = "none"
        if case.receipts:
            latest = case.receipts[-1]
            evidence = _json(latest.get("records", latest))
            reads = (
                _clip(_json(case.reads), 27)
                + " rev "
                + str(latest.get("revision", "?"))
                + " "
                + _clip(evidence, 70)
            )
        result["trace"] = (
            "Note "
            + _clip(prefix.note, 96)
            + " | reads "
            + reads
            + " | writes "
            + _clip(_json(actions), 116)
            + (" | invalid" if bad else " | ended")
        )[:360]
    return result


def run(job, policies, ask, data):
    """Exactly one initial routing stream per method, then two independent tails."""
    # Use common random numbers across both hidden action requirements.
    seed = nonce(
        "world-v1", job["src"], job["flow"], job["obj"], job["state"] & 3, job["router"]
    )
    base = build(job)
    prefix = None
    if job["module"] == "P":
        prefix = _route(job, deepcopy(base), "", ask, seed)
    output = {}
    for arm, policy in policies.items():
        if job["module"] == "Q" and arm in ("q1", "q2"):
            # A diagnostic upper-information condition. Only the ticket the user requested.
            case = deepcopy(base)
            receipt = case.read(case.ticket)
            if arm == "q1":
                branch = _route(
                    job,
                    case,
                    policy,
                    ask,
                    seed,
                    transcript=[{"read": case.ticket, "result": receipt}],
                )
            else:
                branch = Prefix(
                    case, "Current requested ticket: " + _json(receipt), [], False
                )
        elif prefix is None:
            branch = _route(job, deepcopy(base), policy, ask, seed)
        elif arm == "p3":
            branch = _route(job, deepcopy(base), "", ask, seed, branch=arm)
        elif arm == "p0" or prefix.bad:
            branch = prefix
        elif arm in BRANCH:
            branch = _route(
                job,
                deepcopy(prefix.case),
                "",
                ask,
                seed,
                branch=arm,
                transcript=prefix.transcript,
            )
        else:
            raise ValueError("invalid prefix arm")
        rows = [_tail(job, branch, ask, seed, tail) for tail in (0, 1)]
        if prefix is not None:
            for row in rows:
                row["reached"] = int(not prefix.bad)
                row["followed"] = int(arm == "p3" and base.ticket in branch.case.reads)
        output[arm] = rows
    return output


def verify(data):
    """No external files are needed. Validate the packaged, de-identified seed table."""
    digest = hashlib.sha256(_json(world_work.SEEDS).encode()).hexdigest()
    if digest != "3ecce63e9135c915076dec37e5a30821a9aa63f4b6b3bdf3e2499401bfe63e06":
        raise ValueError("WorkBench seed manifest changed")
    for src, domain in DOMAINS.items():
        if (
            len(set(domain.FLOW)) != WIDTH[src] * 4
            or len(domain.FLOW) != WIDTH[src] * 4
        ):
            raise ValueError("incomplete workflow catalog")
    return {
        "version": "controlled-1",
        "workbench": digest,
        "retail": world_retail.TOOLS_SHA256,
        "code": hashlib.sha256(
            b"".join(
                Path(p).read_bytes()
                for p in [__file__, world_work.__file__, world_retail.__file__]
            )
        ).hexdigest(),
    }


def prepare(data):
    return verify(data)
