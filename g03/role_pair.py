"""G03 单个 Router 前缀配两个冻结 Worker。只返回匿名指标和计量。"""

from __future__ import annotations

from copy import deepcopy
from time import perf_counter

import episodes
import prefix_probe as pp
import validation
from sources_g02 import check

MODELS = ("4", "9")
# 续跑可改变全程的直调次数、截断和用量。其余前缀信息及首派正文长度必须相同。
SHARED = validation.PREFIX - {"router_attempts", "generation_truncated", "usage"}


def _condition(row, i, prompt, router):
    check(row.domain in ("finance", "daily_life") and row.split in ("P", "T"), "G03 domain/split")
    check(type(i) is int and 16 <= i <= (23 if row.split == "P" else 17), "G03 stream")
    check(prompt in ("A", "B") and router in MODELS, "G03 prompt/router")


def _counter(model):
    return dict(pp.usage(), model=model, seconds=0.0, truncated=0)


class _Route:
    """由 G02 记录器解析并检查消息。这里仅在调用引擎前区分角色。"""

    def __init__(self, rollout, engines, cost, worker=None, expected=None):
        self.rollout, self.engines, self.cost = rollout, engines, cost
        self.worker, self.expected = worker, expected
        self.first = None

    def generate(self, messages, **opts):
        is_worker = messages[0]["content"].startswith(self.rollout.WORKER + "\n")
        if self.worker is None:
            check(not is_worker, "worker in prefix")
            counter = self.cost["prefix"]
        else:
            if self.first is None:
                check(is_worker, "first continuation must be worker")
                self.first = deepcopy((messages, opts))
                check(self.expected is None or self.first == self.expected, "first worker input changed")
            counter = self.cost[self.worker]["worker" if is_worker else "router"]
        engine = self.engines[counter["model"]]
        start = perf_counter()
        response = engine.generate(messages, **opts)
        counter["seconds"] += perf_counter() - start
        pp.count_tokens(counter, response)
        counter["truncated"] += int(response["finish_reason"] in ("length", "context"))
        return response


def run_pair(v, engines, row, i, prompt, router):
    """共享一次物理前缀。每条路径的 usage 都含前缀，实际开销只累加 cost。"""
    _condition(row, i, prompt, router)
    episodes._check(row, v.harness, i)
    r = v.rollout
    check(r.HUB.count(pp.ORIGINAL) == 1, "G03 router template")
    check(set(engines) == set(MODELS) and engines["4"] is not engines["9"], "two frozen engines")
    seed = r.nonce("survey", r.nonce("survey", row.domain), "first", row.key, i)
    cost = {w: dict(router=_counter(router), worker=_counter(w)) for w in MODELS}
    cost["prefix"] = _counter(router)
    prefix = episodes._Run(v, _Route(r, engines, cost), row, prompt)
    snapshot = prefix.prefix(seed)
    if "to" not in snapshot:
        prefix.terminal(snapshot, snapshot)
        arms = {w: deepcopy(prefix.m) for w in MODELS}
    else:
        arms = {}
        first = None
        # 首派前的会话已经关闭。Team.finish 各自创建会话、重放工具并核对回执和写入。
        for w in MODELS if i % 2 == 0 else reversed(MODELS):
            route = _Route(r, engines, cost, w, first)
            run = episodes._Run(v, route, row, prompt, prefix.m)
            result = run.finish(snapshot, snapshot["original"], seed)
            check(route.first is not None and run.public == prefix.public, "worker session mismatch")
            first = route.first
            start = len(snapshot["events"])
            check(result["events"][:start] == snapshot["events"], "prefix replay mismatch")
            trace = run.terminal(snapshot, result)
            check(
                trace["recipient"] == snapshot["to"] and trace["body"] == snapshot["original"],
                "first handoff mismatch",
            )
            run.m["usage"] = pp.totals([prefix.m["usage"], run.m["usage"]])
            arms[w] = run.m
    pair = dict(arms=arms, cost=cost)
    validate_pair(pair, row, i, prompt, router)
    return pair


def _validate_counter(c, model):
    check(
        set(c) == set(pp.TOKENS) | {"model", "seconds", "truncated"} and c["model"] == model,
        "role or model mismatch",
    )
    validation.usage({k: c[k] for k in pp.TOKENS})
    check(
        validation.number(c["seconds"])
        and (c["requests"] or c["seconds"] == 0)
        and validation.count(c["truncated"])
        and c["truncated"] <= c["requests"],
        "role cost",
    )


def validate_pair(pair, row, i, prompt, router):
    """校验首派一致性、两条完整路径及物理计量。返回去重后的三项用量。"""
    _condition(row, i, prompt, router)
    check(
        set(pair) == {"arms", "cost"}
        and set(pair["arms"]) == set(MODELS)
        and set(pair["cost"]) == {"prefix", *MODELS},
        "pair fields",
    )
    arms, cost = pair["arms"], pair["cost"]
    prefix = cost["prefix"]
    _validate_counter(prefix, router)
    check(1 <= prefix["requests"] <= 16, "prefix length")
    physical = [prefix]
    for w in MODELS:
        a, suffix = arms[w], cost[w]
        validation.validate_arm(a, prompt, row)
        check(set(suffix) == {"router", "worker"}, "continuation fields")
        _validate_counter(suffix["router"], router)
        _validate_counter(suffix["worker"], w)
        physical.extend(suffix.values())
        path = [prefix, *suffix.values()]
        check(
            a["usage"] == pp.totals(path)
            and a["generation_truncated"] == int(any(c["truncated"] for c in path)),
            "path accounting",
        )
        check(
            a["continued"] == a["handoff"] == int(a["characters"] > 0)
            and a["replan_usage"] == pp.usage()
            and a["error_phase"] != "edit"
            and not any(a[k] for k in ("changed", "blocked", "replanned", "repeated_direct")),
            "unexpected intervention",
        )
        nr = prefix["requests"] + suffix["router"]["requests"]
        nw = suffix["worker"]["requests"]
        check(
            nr <= 16
            and a["direct_calls"] <= a["router_calls"] <= a["router_attempts"] <= nr
            and a["worker_calls"] <= nw <= 10 * (nr - a["router_attempts"])
            and int(nw > 0) == a["handoff"],
            "role request counts",
        )
        check(prefix["requests"] == a["direct_calls"] + 1 - a["prefix_limit"], "prefix requests")
        if not a["handoff"]:
            check(
                not suffix["router"]["requests"] and a["direct_calls"] == a["router_calls"],
                "continuation without handoff",
            )
    shared = SHARED | {"pre_H", "pre_B"} if row.split == "P" else SHARED
    check(all(arms["4"][k] == arms["9"][k] for k in shared), "prefix mismatch")
    if not arms["4"]["handoff"]:
        check(arms["4"] == arms["9"], "shared terminal mismatch")
    return pp.totals(physical)
