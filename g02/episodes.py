"""单个配对根的同步诊断。调用方负责来源 pin、模型、并行调度及匿名汇总。

arms 只含枚举、计数和允许的终局指标。traces 只留在内存，已移除所有
工具 output、评分和标签。勿保存 traces。执行失败直接抛出，禁止补零。
"""
from __future__ import annotations

from copy import deepcopy

if __package__:
    from . import prefix_probe as pp
else:
    import prefix_probe as pp


STYLES = {"L": "length", "U": "boundary", "D": "delivery", "J": "both"}
REPLAN = ("Direct tool calls are blocked. Replan once. Delegate to a listed teammate "
          "or reply to the user. That direct call was not executed.")


def _check(row, h, i):
    pp.require(type(i) is int and i >= 0)
    pp.require(row.domain in ("finance", "daily_life") and row.split in ("P", "T"))
    pp.require(row.key in h._manifest(row.domain, target=False)[row.split])
    pp.require(row.counter == (row.domain == "daily_life" and row.key == h._id("dl-t17")))
    pp.require(row.c7 == (row.domain == "finance" and row.key == h._id("fin-t45")))


def _c7(public, events, writes):
    """只看结构。回执和写入仍不能证明内容正确。"""
    expected = pp.metadata("finance", public["goal"])
    reports = same = role = written = matching = 0
    for seq, event in enumerate(events, 1):
        if event["type"] != "tool" or event["tool"] != "submit_compliance_report":
            continue
        reports += 1
        args = event["args"]
        same_case = args.get("case_id") == expected["request_id"]
        same_role = event["role"] == "compliance_analyst"
        has_write = seq in writes and bool(event["output"].strip())
        same += same_case
        role += same_role
        written += has_write
        matching += int(same_case and same_role and has_write
                        and args.get("client_id") == expected["client_id"]
                        and args.get("portfolio_id") == expected["portfolio_id"]
                        and args.get("report_type") == "suitability")
    return dict(c7_reports=reports, c7_wrong_case=reports - same, c7_same_case=same,
                c7_duplicate=max(0, same - 1), c7_extra=max(0, reports - 1),
                c7_role=role, c7_written=written, c7_matching=matching,
                c7_shape=int(reports == matching == 1))


def _reuse(source, name, edit=None):
    """继承完整的轨迹指标，计费只计当前臂新增的实际请求。"""
    return dict(source, reused=name, continued=0, changed=0, replan_usage=pp.usage(),
                usage=pp.usage() if edit is None else edit["usage"],
                generation_truncated=int(source["generation_truncated"] or
                                         (edit is not None and edit["generation_truncated"])))


class _Run:
    """每臂独占一个记录器。原版 Team 管理动作执行、重放、轮数和评分。"""

    def __init__(self, v, engine, row, arm, frozen=None):
        self.h, self.r, self.engine, self.row, self.arm = v.harness, v.rollout, engine, row, arm
        self.native = row.split == "P"
        self.phase = "prefix"
        self.worker_turns = 0
        if frozen is None:
            self.m = dict(first_action=None, role=0, generation_truncated=0, prefix_limit=0,
                          router_attempts=0, direct_calls=0, blocked=0, replanned=0,
                          repeated_direct=0, usage=pp.usage(), replan_usage=pp.usage(),
                          reused="none", changed=0, continued=0, characters=0,
                          error_phase="none", error_kind="none")
            self.m.update(dict.fromkeys((k for k in pp.METRICS if k != "limit"), 0))
        else:
            # 所有编辑和换流都继承同一个原始 B 前缀的统计量，不重计其成本。
            self.m = dict(frozen, usage=pp.usage(), replan_usage=pp.usage())
        self.executed = self.m["direct_calls"]

    @property
    def team(self):
        # Team 本身无回合状态。即用即建，避免 Team 和记录器相互持有已关闭的 Session。
        return self.r.Team(self, self.session)

    def session(self, key):
        row = self.row
        pp.require(key == row.key)
        s = self.h.Session(row.folder, key)
        try:
            pp.require(s.split == row.split and s.domain == row.domain)
            if self.arm == "C":
                s.public = dict(s.public, goal=pp.roster_goal(s.public))
            self.current = s
            self.public = p = s.public
            self.roles = [a["role"] for a in p["agents"] if a["role"] != p["hub"]]
            self.tools = {t["name"]: t.get("parameters") for t in p["tools"]}
            self.system = self.r.HUB + "\n" + self.r.role_card(p, p["hub"]).get("system_prompt", "")
            return s
        except BaseException:
            s.close()
            raise

    def _issue(self, phase, kind):
        if self.m["error_phase"] == "none":
            self.m.update(error_phase=phase, error_kind=kind)
        if phase == "prefix" and kind in pp.METRICS:
            self.m[kind] = 1

    def _sample(self, messages, opts, replan=False):
        response = self.engine.generate(messages, **opts)
        pp.count_tokens(self.m["usage"], response)
        if replan:
            pp.count_tokens(self.m["replan_usage"], response)
        self.m["generation_truncated"] |= int(response["finish_reason"] in ("length", "context"))
        return response

    def _parse(self, text, worker):
        try:
            a = self.r._action(text, {"tool", "report"} if worker else {"tool", "delegate", "final"})
        except ValueError:
            try:
                self.r.dump(self.r.read_object(text))
            except ValueError:
                return "invalid_json", None
            return "invalid_action", None
        return next(k for k in ("tool", "delegate", "final", "report") if k in a), a

    def generate(self, messages, **opts):
        """仅 Router 改提示或拦截。Worker 原样执行，编辑器由 v3 Team.edit 构造。"""
        pp.require(opts["mode"] == "base")
        system = messages[0]["content"]
        if self.phase == "edit":
            pp.require(system == self.r.EDIT + "\n" + self.r.REWRITE[STYLES[self.arm]])
            return self._sample(messages, opts)
        worker = system.startswith(self.r.WORKER + "\n")
        phase = "worker" if worker else self.phase
        m = self.m
        if worker:
            pp.require(self.phase == "router")
            self.worker_turns += 1
        else:
            self.worker_turns = 0
            pp.require(system == self.system)
            if self.arm not in ("A", "H"):
                replacement = system.replace(pp.ORIGINAL, pp.COORDINATE, 1)
                messages = [dict(messages[0], content=replacement), *messages[1:]]
        reply = self._sample(messages, opts)
        while True:
            kind, a = self._parse(reply["text"], worker)
            if m["first_action"] is None:
                m["first_action"] = kind
            if worker or kind != "tool":
                break
            m["router_attempts"] += 1
            if phase == "prefix":
                m["direct_attempt"] = 1
            if self.arm != "H":
                break
            m["blocked"] += 1
            if m["replanned"]:
                m["repeated_direct"] = 1
                self._issue(phase, "blocked_repeat")
                # 空对象触发原版 Router 的协议终止，不调用工具、不虚构用户回复。
                return dict(reply, text="{}")
            m["replanned"] = 1
            retry = [dict(messages[0], content=system + "\n" + REPLAN), *messages[1:]]
            reply = self._sample(retry, dict(opts, seed=self.r.nonce(opts["seed"], "replan")), True)

        if a is None:
            self._issue(phase, kind)
        elif kind == "delegate":
            unknown = a["delegate"] not in self.roles
            missing = not isinstance(a.get("task"), str) or not a["task"].strip()
            if unknown:
                self._issue(phase, "unknown_recipient")
                if phase == "prefix":
                    m["unknown_missing_role"] = int(self.row.counter and a["delegate"] == pp.OLD)
            if missing:
                self._issue(phase, "missing_task")
        elif kind == "final" and phase == "prefix":
            m["early_final"] = 1
        elif kind == "tool":
            tool, args = a["tool"], a.get("args", {})
            if (not isinstance(tool, str) or tool not in self.tools or not isinstance(args, dict)
                    or (self.tools[tool] is not None and args.keys() - self.tools[tool].keys())):
                self._issue(phase, "invalid_tool")
            else:
                self.executed += 1
                if self.executed >= self.r.TOOL_LIMIT:
                    self._issue(phase, "tool_limit")
                elif worker and self.worker_turns >= self.r.WORKER_TURNS:
                    self._issue(phase, "turn_limit")
        return reply

    def prefix(self, seed):
        p = self.team.prefix(self.row.key, seed, "first", native=self.native)
        calls = sum(e["type"] == "tool" for e in p["events"])
        hit = "to" in p
        pp.require(self.executed == calls and self.m["first_action"] is not None)
        self.m.update(role=self.roles.index(p["to"]) + 1 if hit else 0,
                      direct_calls=calls, direct=int(calls > 0),
                      handoff=int(hit), handoff_no_direct=int(hit and not calls),
                      prefix_limit=int(p["limit"]), protocol_bad=int(p["bad"] > 0))
        if p["limit"]:
            self._issue("prefix", "turn_limit")
        return p

    def finish(self, p, text, seed):
        self.m.update(continued=1, characters=len(text), changed=int(text != p["original"]))
        if not text.strip():
            self._issue("edit", "empty_edit")
        self.phase = "router"
        return self.team.finish(p, text, seed, native=self.native)

    def terminal(self, p, result):
        """按 v3 的 1 起始事件序号计数。重放已经包含在完整序列中，只计一次。"""
        m = self.m
        events = result["events"]
        hub = self.public["hub"]
        writes = set(self.current.writes)
        calls = {i for i, e in enumerate(events, 1) if e["type"] == "tool"}
        router = {i for i in calls if events[i - 1]["role"] == hub}
        workers = calls - router
        pp.require(writes <= calls and len(writes) == result["writes"])
        pp.require(len(calls) == self.executed == result["calls"])
        start = len(p["events"])
        recipient = body = None
        first = set()
        if "to" in p and len(events) > start:
            msg = events[start]
            pp.require(msg["type"] == "message" and msg["role"] == hub and msg["to"] == p["to"])
            recipient, body = msg["to"], msg["text"]
            # 首个 Worker 区间不含委派消息，包含回报，和原版 work.handoff 一致。
            end = next(i for i, e in enumerate(events, 1)
                       if i > start + 1 and e["type"] == "message"
                       and e["role"] == recipient and e["to"] == hub)
            first = set(range(start + 2, end + 1))
        elif "to" in p:
            pp.require(m["error_kind"] == "empty_edit")
        if result["limit"]:
            self._issue("router", "turn_limit")
        pp.require(not result["bad"] or m["error_phase"] != "none")
        m.update(C=result["C"], Y=result["Y"], calls=len(calls), writes=len(writes),
                 router_calls=len(router), router_writes=len(writes & router),
                 worker_calls=len(workers), worker_writes=len(writes & workers),
                 first_worker_calls=len(calls & first), first_worker_writes=len(writes & first),
                 bad=result["bad"], limit=int(result["limit"]))
        if self.native:
            high = set(result["high_seq"])
            pre = sum(seq <= start for seq in high)
            pp.require(len(high) == result["H"] == result["WH"] + result["RH"])
            m.update(H=result["H"], WH=result["WH"], RH=result["RH"],
                     B=int(bool(high)), WB=int(result["WH"] > 0),
                     pre_H=pre, pre_B=int(pre > 0), first_worker_H=len(first & high))
        if self.row.c7:
            m.update(_c7(self.public, events, writes))
        return dict(public=self.public, events=self.r.canon_events(events), recipient=recipient, body=body)


def run_group(v, engine, row, i):
    """A/B/H 完整终局，R 换流，L/U/D/J 只处理 B 首派，C 仅前缀。"""
    _check(row, v.harness, i)
    r = v.rollout
    pp.require(r.HUB.count(pp.ORIGINAL) == 1)
    seed = r.nonce("survey", r.nonce("survey", row.domain), "first", row.key, i)
    arms, traces = {}, {}
    for arm in ("ABH" if i % 2 == 0 else "BAH"):
        if arm == "H" and not arms["A"]["router_attempts"]:
            arms["H"] = _reuse(arms["A"], "A")
            continue
        run = _Run(v, engine, row, arm)
        p = run.prefix(seed)
        if arm == "B":
            snapshot, frozen = p, deepcopy(run.m)
        result = run.finish(p, p["original"], seed) if "to" in p else p
        trace = run.terminal(p, result)
        arms[arm] = run.m
        if arm == "B":
            traces["B"] = trace

    for arm in ("R", *STYLES):
        if "to" not in snapshot:
            arms[arm] = _reuse(arms["B"], "B")
            traces[arm] = deepcopy(traces["B"])
            continue
        run = _Run(v, engine, row, arm, frozen)
        if arm == "R":
            body = snapshot["original"]
            stream = r.nonce(seed, "R")
        else:
            run.phase = "edit"
            edit_seed = r.nonce(seed, "treatment", snapshot["turn"])
            body = run.team.edit(snapshot, STYLES[arm], edit_seed)["text"]
            stream = seed
            if body == snapshot["original"]:
                arms[arm] = _reuse(arms["B"], "B", run.m)
                traces[arm] = deepcopy(traces["B"])
                continue
        result = run.finish(snapshot, body, stream)
        traces[arm] = run.terminal(snapshot, result)
        arms[arm] = run.m

    if row.counter and i < 4:
        run = _Run(v, engine, row, "C")
        run.prefix(seed)
        arms["C"] = {k: x for k, x in run.m.items() if k not in ("error_phase", "error_kind")}
    return arms, traces
