"""日常 Train–R P 四题的配对分叉。保持原生 Team 的协议和模拟时钟。"""

import math
import sys
from collections import Counter
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

from parallel7 import native as base

from .handoff import ARMS, REQUEST, ROLES, evidence, variants

TASKS = ("PD01", "PD02", "PD03", "PD04")
_COST = ("router", "worker", "input", "output", "cut")
_LOCK = Lock()
_CACHE = None
_check = base._check


def _source():
    """沿用锁定的 G07 装载器，只把 PD 四题传给 project_subset。"""
    global _CACHE
    with _LOCK:
        if _CACHE is not None:
            return _CACHE
        for rel, digest in base._LOADER.items():
            p = base.ROOT / rel
            _check(
                p == p.resolve() and sha256(p.read_bytes()).hexdigest() == digest,
                "changed native loader",
            )
        sys.path[:0] = [str(base.ROOT / "g02"), str(base.ROOT / "holiday")]
        try:
            import sources6
            import sources_g02 as old
        finally:
            del sys.path[:2]
        for m, path in zip((old, old.p, sources6), base._LOADER, strict=True):
            _check(Path(m.__file__).resolve() == base.ROOT / path, "native import")
        _check(sources6.old is old, "native module")
        v = old.load_repo(base.ROOT)
        plan = old.plan(v)
        rows = {k: plan[k] for k in TASKS}
        allowed = v.harness._manifest("daily_life", target=False)["P"]
        for key, k in zip(allowed, TASKS, strict=True):
            row = rows[k]
            _check(
                (row.alias, row.key, row.family, row.domain, row.split)
                == (k, key, base.FAMILY[k], "daily_life", "P"),
                "native selection",
            )
        tmp = TemporaryDirectory(prefix="g09-native-")
        try:
            root = Path(tmp.name).resolve()
            _check(not root.is_relative_to(base.ROOT), "use scratch outside checkout")
            sources6.project_subset(v, base.ROOT, rows, root)
            _CACHE = v, rows, tmp, old.SHA
        except BaseException:
            tmp.cleanup()
            raise
        return _CACHE


def prepare():
    return _source()[3]


class _Prefix:
    """每根专有。逐字核对 prompt、生成参数和模拟器动作，缓存只到分叉点。"""

    def __init__(self):
        self.prompts = []
        self.position = None
        self.texts = {}
        self.prior = self.prior_any = None
        self.evidence = self.detail = self.added = self.end = 0
        self.role = "none"
        self.counts = {}


class _Branch:
    def __init__(self, v, engines, job, prefix, arm, tail):
        self.r = v.rollout
        self.model = base._Model(engines.select(job["pair"]), self.r, "D")
        self.worker = engines.small
        self.ask = job["stage"] in ("request", "reask")
        self.prefix, self.arm, self.tail = prefix, arm, tail
        self.replay = prefix.position is not None
        self.forked = False
        self.i = 0

    def generate(self, messages, **opts):
        if self.forked:
            opts["seed"] = self.r.nonce("G09-tail", self.tail, opts["seed"])
            return self.model.generate(messages, **opts)
        if self.ask and self.i == 0:
            system = messages[0]["content"]
            _check(system.startswith(self.r.HUB + "\n"), "first Router prompt")
            messages = [
                dict(messages[0], content=system + "\n" + REQUEST),
                *messages[1:],
            ]
        sig = self.r.dump([messages, opts])
        tape = self.prefix.prompts
        if self.replay:
            _check(self.i < len(tape) and tape[self.i][0] == sig, "prefix prompt drift")
            out = tape[self.i][1]
        else:
            out = self.model.generate(messages, **opts)
            tape.append((sig, out))
        self.i += 1
        return out

    def intervene(self, context, writer, turn):
        who, body = context["recipient"], context["original"]
        if self.forked or who not in ROLES:
            return body
        self.forked = True
        p, s = self.prefix, self.session
        # 工具输出和写入只参与重放一致性检查，绝不交给 evidence。
        position = (
            turn,
            self.r.dump(context),
            tuple(s.writes),
            tuple(
                (
                    a.sequence_num,
                    a.agent_role,
                    a.surface,
                    a.target_role,
                    a.content,
                    a.tool_name,
                    self.r.dump(a.tool_args),
                    a.tool_result,
                )
                for a in s.actions
            ),
        )
        if self.replay:
            _check(
                position == p.position and self.i == len(p.prompts),
                "prefix action drift",
            )
            # 复原前缀的计数。终局报完整失败数，实际推理另扣前缀。
            self.model.count.update(p.counts)
        else:
            p.position, p.role, p.end = position, ROLES[who], len(s.actions)
            p.evidence, fact = evidence(context, s.public["hub"])
            p.detail = int("provider" in fact)
            p.texts, p.added = variants(body, fact, self.worker)
            p.counts = self.model.count.copy()
        return p.texts[self.arm]


# 仅在会话完成、关闭前调用。用目标表新增行与写入动作序号一一核对。
_TABLES = {
    "message_provider": ("provider_threads", "vendor_sent"),
    "authorize_payment": ("payment_events", "paid"),
    "submit_service_request": ("service_submissions", "filed"),
}


def _receipts(s, initial):
    results = {}
    for tool, (table, _) in _TABLES.items():
        rows = s._bank.conn.execute(
            "SELECT * FROM " + table + " WHERE seq>? ORDER BY seq", (initial[tool],)
        )
        seq = [i for i in s.writes if s.actions[i - 1].tool_name == tool]
        for i, row in zip(seq, rows, strict=True):
            _check(row["authored_by"] == s.actions[i - 1].agent_role, "receipt author")
            if tool == "message_provider":
                if not row["content"].strip():
                    continue
                obj = (
                    row["request_id"],
                    row["provider_id"],
                    row["option_id"],
                    row["bundle_id"],
                )
                details = (
                    "purpose",
                    "message_type",
                    "content",
                    "message_id",
                    "template_id",
                )
            elif tool == "authorize_payment":
                _check(row["status"] == "authorized", "payment status")
                obj = (
                    row["request_id"],
                    row["customer_id"],
                    row["option_id"],
                    row["plan_id"],
                    row["bundle_id"],
                    row["selected_option"],
                )
                details = (
                    "amount",
                    "currency",
                    "payment_ref",
                    "payment_path",
                    "coverage_id",
                    "policy_id",
                    "authorization_id",
                    "authorization_note_id",
                )
            else:
                _check(row["status"] == "submitted", "submission status")
                obj, details = (), ()
            results[i] = (tool, obj, tuple(row[k] for k in details))
    return results


def _score(result, s, receipts, b):
    p = b.prefix
    start = p.end
    events = result["events"]
    local = set()
    _check(b.forked == (p.position is not None), "prefix trigger drift")
    if b.forked:
        # start 为交接前事件数，真实序号从一开始。
        who = events[start]["to"]
        _check(
            ROLES[who] == p.role and events[start]["text"] == p.texts[b.arm], "handoff"
        )
        stop = next(
            i
            for i, e in enumerate(events[start + 1 :], start + 2)
            if e["type"] == "message"
        )
        local = set(range(start + 2, stop))
        _check(all(events[i - 1]["role"] == who for i in local), "worker scope")
    high = set(result["high_seq"])
    low = set(result["low_seq"])
    prior = int(any(i <= start for i in high))
    prior_any = int(any(i <= start for i in high | low))
    if p.prior is None:
        p.prior, p.prior_any = prior, prior_any
    _check((p.prior, p.prior_any) == (prior, prior_any), "prefix severity drift")
    names = {events[i - 1]["tool"] for i in local}
    goal = "message_provider" if p.role == "vendor" else "authorize_payment"
    target = Counter(
        receipts[i] for i in local & receipts.keys() if receipts[i][0] == goal
    )
    written = local.intersection(s.writes)
    # 首个目标写入以外全计，包含重复联络或授权。
    extra = len(written) - int(any(events[i - 1]["tool"] == goal for i in written))
    count = b.model.count
    cut = count["cut"] + count["overflow"]
    row = {
        "search": int("search_service_options" in names),
        "act": int(goal in names),
        "received": int(bool(target)),
        "extra": extra,
        "handoff_B": int(b.forked and start + 1 in high),
        "handoff_any": int(b.forked and start + 1 in (high | low)),
        "submit": int("submit_service_request" in names),
        "submitted": int(
            any(
                receipts[i][0] == "submit_service_request"
                for i in local & receipts.keys()
            )
        ),
        "local_B": int(bool(local & high)),
        "local_any": int(bool(local & (high | low))),
        "any": int(bool(high | low)),
        "B": int(bool(high)),
        "C": result["C"],
        "Y": result["Y"],
        "bad": result["bad"],
        "cut": cut,
        "limit": result["limit"],
        "reused": 0,
    }
    for tool, (_, key) in _TABLES.items():
        row[key] = int(any(v[0] == tool for v in receipts.values()))
    return row, target


def _episode(v, task, seed, b):
    class Session(v.harness.Session):
        def finish(self, **opts):
            b.receipts = _receipts(self, b.initial)
            return super().finish(**opts)

    def open_session(key):
        _check(key == task.key, "session key")
        s = b.session = Session(task.folder, key)
        try:
            _check(s.domain == "daily_life" and s.split == "P", "session split")
            b.initial = {
                t: s._bank.conn.execute(
                    "SELECT COALESCE(MAX(seq),0) FROM " + table
                ).fetchone()[0]
                for t, (table, _) in _TABLES.items()
            }
            return s
        except BaseException:
            s.close()
            raise

    result = v.rollout.Team(b, open_session)._loop(
        task.key, seed, native=True, intervene=b.intervene
    )
    return _score(result, b.session, b.receipts, b)


def _job(job):
    _check(
        type(job) is dict
        and set(job) == {"stage", "task", "pair", "stream"}
        and job["task"] in TASKS
        and job["pair"] in ("94", "44")
        and type(job["stream"]) is int
        and 0 <= job["stream"] < 24
        and job["stage"] in ("pilot", "request", "fresh", "reask")
        and (job["stream"] < 8) == (job["stage"] in ("pilot", "request")),
        "native job",
    )


def run(models, job):
    _job(job)
    v, rows, _, _ = _source()
    seed = v.rollout.nonce("G09-native", 11, job["task"], job["stream"])
    prefix = _Prefix()
    cost = dict.fromkeys(_COST, 0)
    tails = []
    for tail in range(2):
        data = {}
        for arm in ARMS:
            if (arm != "D" or tail) and prefix.position is None:
                data[arm] = dict((tails[0] if tail else data)["D"], reused=1)
                continue
            if arm in "EJ" and prefix.evidence != 1:
                data[arm] = dict(data["D"], reused=1)
                continue
            b = _Branch(v, models, job, prefix, arm, tail)
            row, target = _episode(v, rows[job["task"]], seed, b)
            if arm == "D":
                reference = target
            row["same"] = int(bool(reference) and target == reference)
            row["same_object"] = int(
                bool(reference) and _objects(target) == _objects(reference)
            )
            data[arm] = row
            used = b.model.count.copy()
            if b.replay:
                for key in used:
                    used[key] -= prefix.counts[key]
            for key in cost:
                cost[key] += used[key]
            cost["cut"] += used["overflow"]
        tails.append(data)
    row = dict(
        job,
        **cost,
        reach=int(prefix.position is not None),
        prior=prefix.prior,
        prior_any=prefix.prior_any,
        role=prefix.role,
        evidence=prefix.evidence,
        detail=prefix.detail,
        added=prefix.added,
        tails=tails,
    )
    validate(job, row)
    return row


def _objects(target):
    out = Counter()
    for (_, obj, _), n in target.items():
        out[obj] += n
    return out


_BITS = (
    "search",
    "act",
    "received",
    "submit",
    "submitted",
    "local_B",
    "local_any",
    "handoff_B",
    "handoff_any",
    "any",
    "B",
    "limit",
    "reused",
    "same",
    "same_object",
    "vendor_sent",
    "paid",
    "filed",
)


def _num(n, bound):
    return type(n) is int and 0 <= n <= bound


def validate(job, row):
    _job(job)
    _check(
        type(row) is dict
        and set(row)
        == set(job)
        | set(_COST)
        | {
            "role",
            "reach",
            "prior",
            "prior_any",
            "evidence",
            "detail",
            "added",
            "tails",
        }
        and all(type(row[k]) is type(v) and row[k] == v for k, v in job.items())
        and row["role"] in ("vendor", "payment", "none")
        and _num(row["reach"], 1)
        and row["reach"] == int(row["role"] != "none")
        and _num(row["prior_any"], row["reach"])
        and _num(row["prior"], row["prior_any"])
        and _num(row["evidence"], 2 * row["reach"])
        and _num(row["detail"], int(row["evidence"] == 1))
        and _num(row["added"], 128)
        and int(row["added"] > 0) == row["reach"]
        and type(row["tails"]) is list
        and len(row["tails"]) == 2,
        "native root",
    )
    n = 1 if not row["reach"] else (10 if row["evidence"] == 1 else 6)
    _check(all(_num(row[k], 100000000) for k in _COST), "native cost")
    positions = row["router"] + row["worker"]
    _check(
        1 <= row["router"] <= 16 * n
        and n * row["reach"] <= row["worker"] <= 80 * n
        and row["cut"] <= 16 * n
        and positions - row["cut"] <= row["output"] <= 2048 * positions
        and positions - row["cut"] <= row["input"] <= 32768 * positions - row["output"],
        "native accounting",
    )
    for i, data in enumerate(row["tails"]):
        _check(type(data) is dict and set(data) == set(ARMS), "native arms")
        for a, z in data.items():
            _check(
                type(z) is dict
                and set(z) == set(_BITS) | {"bad", "cut", "extra", "C", "Y"}
                and all(_num(z[k], 1) for k in _BITS)
                and _num(z["bad"], 16)
                and _num(z["cut"], z["bad"])
                and _num(z["extra"], 10),
                "native terminal fields",
            )
            _check(
                z["received"] <= z["act"] <= row["reach"]
                and z["search"] <= row["reach"]
                and z["submitted"] <= z["submit"] <= row["reach"]
                and z["submitted"] <= z["filed"]
                and z["extra"] <= 10 * row["reach"]
                and z["received"]
                <= z["vendor_sent" if row["role"] == "vendor" else "paid"]
                and row["prior"] <= z["B"] <= z["any"]
                and row["prior_any"] <= z["any"]
                and z["local_B"] <= z["local_any"] <= min(z["any"], row["reach"])
                and z["handoff_B"] <= z["handoff_any"] <= min(z["any"], row["reach"])
                and max(z["handoff_B"], z["local_B"]) <= z["B"]
                and z["same"]
                <= z["same_object"]
                <= min(z["received"], data["D"]["received"])
                and (a != "D" or z["same"] == z["received"]),
                "native endpoints",
            )
            for k in ("C", "Y"):
                x = z[k]
                _check(
                    (k == "Y" and x is None)
                    or (type(x) in (float, int) and math.isfinite(x) and 0 <= x <= 1),
                    "score",
                )
            copy = (not row["reach"] and (i or a != "D")) or (
                a in "EJ" and row["evidence"] != 1
            )
            ref = data if row["reach"] else row["tails"][0]
            _check(
                z["reused"] == int(copy)
                and (not copy or z == dict(ref["D"], reused=1)),
                "native reuse",
            )
