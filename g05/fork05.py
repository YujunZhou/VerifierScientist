"""两题 P，冻结 Team 逐请求分叉。含原文、状态与审计证据的对象仅供本根内存使用。"""

import json
from array import array
from dataclasses import dataclass, field
from hashlib import sha256
from types import SimpleNamespace

import ab
import acquire44
import episodes
import guided
import prefix_probe as pp
from context_guard import Window
from sources_g02 import check


def _digest(*items):
    return sha256(
        json.dumps(items, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    ).digest()


def _state(h, s):
    """全库及审计表、库外计数器、角色、时钟、动作（含完整回执）和写入位置。"""
    b = s._bank
    c = b.conn
    db = c.serialize() if hasattr(c, "serialize") else "\n".join(c.iterdump()).encode()
    clock = h._CLOCK.get().isoformat() if hasattr(h, "_CLOCK") else None
    origin = h._START.isoformat() if hasattr(h, "_START") else None
    tools = {k: sorted(v) for k, v in getattr(s, "_tools", {}).items()}
    return _digest(
        sha256(db).hexdigest(),
        c.total_changes,
        c.in_transaction,
        {k: v for k, v in vars(b).items() if k not in ("conn", "seed_dir")},
        s.public,
        s._private,
        s.writes,
        origin,
        clock,
        sorted(getattr(s, "_roles", ())),
        tools,
        [a.model_dump(mode="json") if hasattr(a, "model_dump") else a for a in s.actions],
    )


def _tokens(ids):
    return sha256(array("I", ids)).digest()


@dataclass(frozen=True, repr=False)
class _Proof:
    request: bytes
    prompt: bytes
    output: bytes
    original: str
    finish: str
    n: int
    m: int


@dataclass(frozen=True)
class Step:
    role: str
    raw: str = field(repr=False)
    cut: bool
    before: int
    removed: int
    _proof: _Proof = field(repr=False)


class _Session:
    """Team 在首派处另开会话。回放后的第一条消息发出前核验，结束时在 close 前核验。"""

    def __init__(self, path, session):
        self.path, self.inner = path, session
        self.handoff = path.phase == "router"

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def message(self, *args):
        if self.handoff:
            check(_state(self.path.h, self.inner) == self.path._pre, "fork handoff reset")
            self.handoff = False
        self.inner.message(*args)

    def finish(self, **kw):
        check(not self.handoff, "fork incomplete handoff")
        before = _state(self.path.h, self.inner)
        result = self.inner.finish(**kw)
        self.path._end = before, _state(self.path.h, self.inner), _digest(result)
        self.path.high_seq = tuple(result["high_seq"])
        return result


def _check_edit(r, action):
    p = action._proof
    if action.raw == p.original:
        return
    check(action.role == "router" and not action.cut and isinstance(action.raw, str), "fork edit role")
    old, new = r.read_object(p.original), r.read_object(action.raw)
    check(
        set(old) == set(new) == {"delegate", "task"}
        and old["delegate"] == new["delegate"]
        and isinstance(old["task"], str)
        and old["task"].strip()
        and isinstance(new["task"], str)
        and new["task"].strip(),
        "fork edit task",
    )


class _Drawn(Exception):
    """Exit through Team's session cleanup as soon as the alternative has been sampled."""


class _Path(ab._Path):
    def __init__(self, v, meters, row, size, seed, parent, at, action):
        super().__init__(v, meters, row, "enum", size)
        self.seed, self._parent, self._at, self._action = seed, parent, at, action
        self.calls, self.steps = [], []
        self._trail = b""
        self._full = parent is not None and at == len(parent.steps) - 1 and action == parent.steps[at]
        # ab 添加名单和 enum 之后再比较真正的模型请求。所有计费只走原 _TeamMeter。
        self._meters = meters
        self.engine = {s: SimpleNamespace(generate=self._invoke) for s in meters}

    def session(self, key):
        old = getattr(self, "current", None)
        s = super().session(key)
        try:
            check(
                s is not old and not s.actions and not s.writes and s._bank is not None,
                "fork dirty session",
            )
            return _Session(self, s)
        except BaseException:
            s.close()
            raise

    def _request(self, messages, opts, replan):
        turn = self.turn - 1
        expected = (
            self.r.nonce(self.seed, "worker", turn, self.worker_turns - 1)
            if self.worker
            else self.r.nonce(self.seed, "router", turn)
        )
        check(not replan and opts["seed"] == expected, "fork stream position")
        key = "worker_usage" if self.worker else "router_usage"
        previous = self.m[key].copy()
        n = len(self.calls)
        reply = super()._request(messages, opts, replan)
        if len(self.calls) == n:
            self.m[key] = previous
            self.m["replayed_requests"] += 1
        return reply

    def _invoke(self, messages, **opts):
        i = len(self.steps)
        check(i == len(self.m["turns"]), "fork step count")
        role = "worker" if self.worker else "router"
        size = "4" if self.worker else self.size
        meter = self._meters[size]
        before = len(self.current.actions)
        self._pre = _state(self.h, self.current)
        backend = None
        if isinstance(meter, guided.Meter):
            e = meter.engine
            backend = (sorted(e._stop), e.tokenizer.eos_token_id, e._vocab)
        req = _digest(
            self._pre.hex(),
            self._trail.hex(),
            self.row.key,
            self.size,
            size,
            backend,
            role,
            self.phase,
            self.turn,
            self.worker_turns,
            self.roles,
            self.tools,
            self.m["turns"],
            messages,
            {k: v for k, v in opts.items() if k != "seed"},
        )
        step = None
        if i <= self._at:
            ref = self._parent.steps[i]
            check(
                req == ref._proof.request and (role, before) == (ref.role, ref.before),
                "fork shared state changed",
            )
            step = ref if i < self._at else self._action
            if backend is not None:
                # 连截窗与模板分词都重做，只跳过生成。禁止不同分词结果共享同一个状态。
                window = Window(SimpleNamespace(generate=e._prompt))
                ids = window.generate(messages)
                check(
                    (window.removed, _tokens(ids)) == (ref.removed, ref._proof.prompt),
                    "fork visible tokens changed",
                )
        if step is None:
            check(not self._full, "fork extra request")
            one = acquire44._TeamMeter(
                meter,
                size,
                "enum",
                "worker" if self.worker else self.phase,
                self.roles,
                "draw" if i == 0 else "tail",
            )
            reply = one.generate(messages, **opts)
            c = one.record
            self.calls.append(c)
            p = _Proof(
                req,
                _tokens(reply["prompt_ids"]),
                _tokens(reply["generated_ids"]),
                reply["text"],
                c["finish"],
                c["prompt_tokens"],
                c["generated_tokens"],
            )
            step = Step(role, reply["text"], bool(c["truncated"]), before, c["removed"], p)
        else:
            p = step._proof
            check(
                p.request == req
                and step.role == role
                and step.before == before
                and step.cut is (p.finish != "eos")
                and step.removed == ref.removed
                and p.prompt == ref._proof.prompt,
                "fork action state",
            )
            _check_edit(self.r, step)
            reply = dict(
                text=step.raw, finish_reason=p.finish, prompt_ids=range(p.n), generated_ids=range(p.m)
            )
        self.steps.append(step)
        if self.draw_only and i == self._at:
            raise _Drawn()
        self._trail = _digest(req.hex(), step.raw, step.cut, step.removed)
        return reply

    def _snapshot(self):
        # 只读引用发出去后，拒绝被调用端改过的共享前缀。校验在新增生成之前。
        return tuple(self.steps), _digest(
            self.events, self.current.writes, self.high_seq, self.public, self.m["turns"]
        )

    def play(self):
        self.execute(self.seed)
        ab._validate_turns(self.m, "enum")
        check(
            len(self.steps) == len(self.calls) + self.m["replayed_requests"]
            and self.m["physical_usage"]["requests"] == len(self.calls)
            and self.m["usage"]["requests"] == len(self.steps),
            "fork request accounting",
        )
        if self._parent is not None:
            p = self._parent
            check(len(self.steps) > self._at, "fork not reached")
            n = self.steps[self._at].before
            check(
                self.events[:n] == p.events[:n]
                and self.public == p.public
                and [x for x in self.current.writes if x <= n] == [x for x in p.current.writes if x <= n],
                "fork shared event drift",
            )
            if self._full:
                check(not self.calls and same(self, p), "fork terminal drift")
        self._saved = self._snapshot()
        self._parent = None
        self._action = None
        self.engine = self._meters
        return self


def same(a, b):
    """复核全请求、工具、终局和原生审计。允许回放来源、计费、流种子不同。"""
    return (
        a.size == b.size
        and a.steps == b.steps
        and a.public == b.public
        and a.m["turns"] == b.m["turns"]
        and a.events == b.events
        and a.current.writes == b.current.writes
        and a.high_seq == b.high_seq
        and a._end == b._end
    )


def run(
    v,
    meters,
    row,
    size: str,
    seed: int,
    *,
    prefix=None,
    at=None,
    action=None,
    draw_only=False,
    train_r_panel=False,
):
    """at 为绝对请求下标。重放此前所有请求，at 自然重抽或指定原样动作，之后用 seed 续流。"""
    # Only the natural-action study opts into the eight original Train-R P tasks.
    domains = {"finance": "PF", "daily_life": "PD"}
    allowed = range(1, 5) if train_r_panel is True else (3,)
    check(
        row.split == "P"
        and row.domain in domains
        and row.alias in {f"{domains[row.domain]}{i:02}" for i in allowed},
        "fork scope",
    )
    position = int(row.alias[-2:])
    episodes._check(row, v.harness, 0)
    check(
        v.harness._manifest(row.domain, target=False)["P"][position - 1 : position] == [row.key]
        and v.rollout.HUB.count(pp.ORIGINAL) == 1
        and size in ("4", "9")
        and "4" in meters
        and size in meters
        and (size == "4" or meters["4"] is not meters["9"])
        and type(seed) is int
        and 0 <= seed < 2**63,
        "fork setup",
    )
    if prefix is None:
        check(at is None and action is None, "fork missing prefix")
        at = -1
    else:
        check(
            isinstance(prefix, _Path)
            and prefix.size == size
            and prefix.row.key == row.key
            and type(at) is int
            and 0 <= at < len(prefix.steps)
            and (action is None or isinstance(action, Step)),
            "fork options",
        )
        check(prefix._saved == prefix._snapshot(), "fork modified prefix")
    check(
        not draw_only or (prefix is not None and action is None and prefix.steps[at].role == "router"),
        "alternative draw options",
    )
    path = _Path(v, meters, row, size, seed, prefix, at, action)
    path.draw_only = draw_only
    try:
        result = path.play()
    except _Drawn:
        check(
            draw_only and len(path.calls) == 1 and len(path.steps) == at + 1 and path.current._bank is None,
            "alternative cleanup",
        )
        return SimpleNamespace(calls=path.calls, steps=path.steps)
    check(not draw_only, "missing draw")
    return result
