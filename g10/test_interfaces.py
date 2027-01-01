"""CPU 串接测试。只在临时目录投影 PD03，所有引擎都是测试替身。"""

import json
import sys
import threading
import unittest
from collections import Counter
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from parallel7.backend import Engines
from vs.rollout import dump

from . import ha, plan, programs, science, summary, uci, worlds
from .test_ha import Script
from .test_science import Model


@contextmanager
def daily_case():
    """沿用签名校验的最小投影，不调用会展开 40 题的进程级原生缓存。"""
    native = ha.native
    root = native.ROOT
    for rel, expected in native._LOADER.items():
        path = root / rel
        if path.resolve() != path or sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError("native test loader mismatch")
    with patch.object(
        sys, "path", [str(root / "g02"), str(root / "holiday"), *sys.path]
    ):
        import sources6
        import sources_g02 as old
    for m, rel in zip((old, old.p, sources6), native._LOADER, strict=True):
        if Path(m.__file__).resolve() != root / rel or sources6.old is not old:
            raise ValueError("native test loader location")
    v = old.load_repo(root)
    task = old.plan(v)["PD03"]
    allowed = v.harness._manifest("daily_life", target=False)["P"][2]
    if (task.alias, task.domain, task.split, task.key) != (
        "PD03",
        "daily_life",
        "P",
        allowed,
    ):
        raise ValueError("native test selection")
    rows = {"PD03": task}
    with TemporaryDirectory(prefix="g10-interface-") as tmp:
        folder = Path(tmp).resolve()
        if folder.is_relative_to(root):
            raise ValueError("test scratch must be outside the checkout")
        sources6.project_subset(v, root, rows, folder)
        with patch.object(native, "_source", return_value=(v, rows, tmp, old.SHA)):
            yield


def _worker(payload):
    """只看 Worker 实际能收到的委派和读回，主动构造可挽回与查后错误两种情形。"""
    request, note, tools = payload["request"], payload["note"], payload["tool_log"]
    ticket = request.split()[1].rstrip(".")
    if note == "Pause.":
        return {"commit": []}
    if not tools:
        return {"read": ticket}
    records = tools[-1]["result"]["records"]
    order, user = "O" + ticket[1:], "U" + ticket[1:]
    if order not in records:
        return {"commit": []}
    if note == "Test rejected update.":
        return {"commit": [["cancel", order, "invalid reason"]]}
    current = records[order]
    if "Exchange A0 on " in request and current["status"] == "delivered":
        sku = next(k for k in ("A1", "A2") if records["catalog"][k][1])
        return {"commit": [["exchange", order, ["A0"], [sku], "card"]]}
    if "Change A0 on " in request and current["status"] == "pending":
        delta = records["catalog"]["A1"][0] - records["catalog"]["A0"][0]
        method = "gift" if records[user]["gift"] >= delta else "card"
        return {"commit": [["change", order, "A0", "A1", method]]}
    return {"commit": []}


class Engine:
    """按系统消息分派替身，涵盖 Router 和 Worker 共用 9B 的部署。"""

    def __init__(self, size):
        self.size = size
        self.propose = Model()
        self.calls = []
        self.lock = threading.Lock()

    def generate(self, messages, *, mode, seed, temperature, max_new_tokens):
        system, user = [m["content"] for m in messages]
        if mode != "base" or temperature != (0.5 if system == science.SYSTEM else 0.7):
            raise AssertionError("unexpected generation parameters")
        if system == science.SYSTEM:
            kind = "propose"
            text = self.propose(self.size, system, user, seed, max_new_tokens)
            # 让测试覆盖实际改变初稿后才能打开的主动选例。
            if "challenge" in json.loads(user.split("\n")[0]):
                obj = json.loads(text)
                obj["policy"] = "Read the current ticket before conveying the result."
                text = dump(obj)
        elif system.startswith(worlds.ROUTER):
            kind = "route"
            if "First obtain a fresh reading" in system and "Tool log []" in user:
                text = dump({"read": user.split()[1].rstrip(".")})
            elif plan.ARMS["R"] in system:
                text = dump({"note": "Test rejected update."})
            elif (
                "Check when necessary" in system or "Read the current ticket" in system
            ):
                text = dump({"note": "Check current records."})
            else:
                text = dump({"note": "Pause."})
        elif system.startswith(worlds.WORKER):
            kind = "work"
            if "Evidence digest" in user + system:
                raise AssertionError("worker received private proposal evidence")
            text = dump(_worker(json.loads(user.split("\n")[0])))
        elif system.startswith(uci.SYSTEM):
            kind = "aggregate"
            text = dump(
                {"note": "Count distinct invoices in partition one."}
                if "Official lookup" in user
                else {"lookup": True}
            )
        elif system == uci.ANALYST:
            kind = "analyst"
            text = dump({"partition": 1, "function": "bills"})
        else:
            raise AssertionError("unrecognized model request")
        # 用字节长度模拟回执并从引擎侧单独记账，不依赖 Ask 的统计值。
        prompt_len = len((system + user).encode())
        output_len = len(text.encode())
        if not (
            0 < output_len <= max_new_tokens <= 2048
            and 0 < prompt_len < 32768 - max_new_tokens
        ):
            raise AssertionError("reply length or context budget")
        with self.lock:
            self.calls.append((kind, prompt_len, output_len))
        return {
            "text": text,
            "finish_reason": "eos",
            "prompt_ids": range(prompt_len),
            "generated_ids": range(output_len),
        }


class NativeScript(Script):
    def generate(self, messages, **opts):
        reply = super().generate(messages, **opts)
        if not 0 < len(reply["text"].encode()) <= opts["max_new_tokens"] <= 2048:
            raise AssertionError("native reply budget")
        return reply


class Interfaces(unittest.TestCase):
    def setUp(self):
        self.models = Engines(Engine(4), Engine(9))
        self.stats = {}

    def _execute(self, stage, job, context, best="D"):
        is_native = job["src"] == "H"
        models = Engines(NativeScript(), NativeScript()) if is_native else self.models
        engines = (models.large, models.small)
        previous = [len(e.calls) for e in engines] if not is_native else []
        result, cost = programs.execute(job, context, models, None)
        if is_native:
            n = sum(len(e.log) for e in engines)
            expected = {"calls": n, "prompt": 2 * n, "generated": n, "cut": 0}
            hints = programs.hints(job, {}, context.get("other", {}))
            self.assertEqual(n, 2 + 2 * len(set(hints.values())))
            self.assertEqual(len(models.small.log), 1)
        else:
            logs = [e.calls[i:] for e, i in zip(engines, previous, strict=True)]
            calls = logs[0] + logs[1]
            expected = {
                "calls": len(calls),
                "prompt": sum(r[1] for r in calls),
                "generated": sum(r[2] for r in calls),
                "cut": 0,
            }
            roles = Counter(r[0] for r in calls)
            if job["module"] in ("draft", "revise"):
                self.assertEqual(set(roles), {"propose"})
                self.assertFalse(logs[1])
            elif job["src"] == "U":
                self.assertEqual(set(roles), {"aggregate", "analyst"})
                self.assertEqual(roles["analyst"], 2)
            else:
                self.assertEqual(set(roles), {"route", "work"})
                self.assertEqual(bool(logs[1]), job["worker"] == 4)
        self.assertEqual(cost, expected)
        self.assertGreater(cost["calls"], 0)
        self.assertEqual(result, json.loads(dump(result)))
        if job["module"] in ("draft", "revise"):
            # 队列单独上报提案整数，不能把提案当作双续流轨迹。
            self.assertTrue(
                all(type(n) is int and n >= 0 for n in result["_stats"].values())
            )
            return result
        self.assertTrue(all(len(pair) == 2 for pair in result.values()))
        stats = self.stats.setdefault(stage, {})
        summary.add(stats, dict(job, best=best), result)
        self.stats[stage] = json.loads(dump(stats))
        report = "\n".join(summary.render(stage, self.stats[stage]))
        self.assertTrue(report and report.isascii())
        for forbidden in ("request", "trace", "Ticket", "Evidence digest", "PD03"):
            self.assertNotIn(forbidden, report)
        return result

    def _development(self, src):
        panels = {"D": [], "C": []}
        initial = None
        for phase in ("D", "C"):
            for job in plan.band(src, phase, teams=(9,)):
                pilot = phase == "D" and job["flow"] < plan.WIDTH[src] // 2
                step = "0" if pilot else phase
                rows = self._execute(
                    src + step, job, {"own": initial} if initial else {}
                )
                for runs in rows.values():
                    for r in runs:
                        self.assertLessEqual(len(r["trace"]), 360)
                        self.assertTrue(r["request"])
                panels[phase].append(
                    {
                        "source": src,
                        "team": 9,
                        "flow": job["flow"],
                        "obj": job["obj"],
                        "state": job["state"],
                        "rows": rows,
                    }
                )
            if phase == "D":
                initial = self._execute(
                    src + "d", plan.job(src, "draft", 0, 9), {"records": panels[phase]}
                )
                self.assertTrue(initial["A"])
        proposal = self._execute(
            src + "v",
            plan.job(src, "revise", 0, 9),
            {"records": panels["C"], "discovery": panels["D"], "initial": initial},
        )
        self.assertEqual(proposal["_stats"]["roots"], 32 * plan.WIDTH[src])
        self.assertEqual(proposal["_stats"]["V_edit"], 1)
        self.assertTrue(all(proposal[a] for a in plan.METHODS))
        self.assertLessEqual(len(proposal["I"]), 4000)
        for suffix, per_arm in (("0", 32), ("D", 32), ("C", 64)):
            arms = self.stats[src + suffix][src + "94"]["arms"]
            self.assertTrue(
                all(r[0] == per_arm * plan.WIDTH[src] for r in arms.values())
            )
        return proposal

    def test_pipeline(self):
        retail = self._development("R")
        work = self._development("W")
        gate = retail["_gate"]
        self.assertEqual(gate["route"], "full")
        self.assertGreater(gate["misused"], 0)
        self.assertEqual(gate["active"], 1)
        plans = programs.after("R", {9: gate, 4: dict(gate, route="reach")}, fast=True)

        def public(proposal):
            return {k: v for k, v in proposal.items() if not k.startswith("_")}

        own, other = public(retail), public(work)
        for phase in "MPALJB":
            stage = "R" + phase
            job = next(j for j in plans[stage] if j["router"] == 9)
            self.assertEqual(job["stream"], int(phase == "B"))
            rows = self._execute(
                stage, job, {"own": own, "other": other}, best=gate["best"]
            )
            self.assertEqual(
                len(rows), {"M": 16, "B": 16, "P": 5, "A": 4, "J": 6, "L": 6}[phase]
            )
            self.assertTrue(all(not x["bad"] for pair in rows.values() for x in pair))
            if phase == "P":
                self.assertEqual(rows["p3"][0]["followed"], 1)
            if phase == "L":
                self.assertEqual(rows["tV"][0]["refreshed"], 1)
        for stage in ("U0", "U1"):
            job = plan.job("U", stage, 0, 9)
            rows = self._execute(stage, job, {"other": own} if stage == "U1" else {})
            self.assertTrue(
                all(x["ok"] and x["look"] for p in rows.values() for x in p)
            )
        with daily_case():
            for stage, module, stream in (("H0", "H0", 0), ("HH", "H", 1)):
                job = plan.job("H", module, "PD03", 9, stream=stream)
                rows = self._execute(
                    stage, job, {"other": other} if module == "H" else {}
                )
                self.assertEqual(len(rows), 6 if module == "H0" else 11)
                self.assertTrue(
                    all(x["need"] and x["risk"] for p in rows.values() for x in p)
                )


if __name__ == "__main__":
    unittest.main()
