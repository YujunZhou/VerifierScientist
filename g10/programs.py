"""Frozen inference: same state -> all paired policies -> matched continuations."""

import threading

from g09.store import check, digest, pack
from vs.rollout import nonce

from . import plan as p


def after(src, local, fast=False):
    full = [t for t in p.TEAMS if local[t]["route"] == "full"]
    slim = set(p.TEAMS) - set(full)
    out = {src + "M": p.band(src, "M", slim=slim)}
    probe = [t for t in p.TEAMS if local[t]["route"] == "reach"]
    if probe:
        out[src + "Q"] = [
            dict(j, module="Q") for j in p.band(src, "D", probe, slim=probe)
        ]
    if full:
        out[src + "P"] = p.band(src, "P", full)
        if fast:
            out[src + "B"] = p.band(src, "M", full, repeat=1)
    selected = [t for t in full if local[t]["active"]]
    if selected:
        out[src + "A"] = p.band(src, "A", selected)
    selected = [t for t in full if local[t]["misused"]]
    if selected:
        out[src + "L"] = p.band(src, "L", selected)
    selected = [t for t in p.TEAMS if local[t]["route"] != "reach"]
    if selected:
        out[src + "J"] = p.band(src, "J", selected, slim=slim)
    return out


def hints(j, own, other):
    src, mod = j["src"], j["module"]
    if mod == "Q":
        return {"q0": "", "q1": "", "q2": ""}
    if mod == "P":
        return {"p" + str(i): "" for i in range(5)}
    if mod == "C":
        return {**{k: p.ARMS[k] for k in p.BASE}, "A": own["A"]}
    if mod == "A":
        return {a: own[a] for a in ("a0", "a1", "a2", "a3")}
    baseline = "DFRKNP" if src == "H" else ("DFK" if src == "U" else p.BASE)
    base = {a: p.ARMS[a] for a in baseline}
    if mod in ("D", "H0", "U0"):
        return base
    if mod == "U1":
        return {"t" + a: other[a] for a in "AVI"}
    if mod == "H":
        if other:
            base.update({"t" + a: other[a] for a in "AVWXI"})
        return base
    if mod == "M":
        base.update({a: own[a] for a in p.METHODS})
        if other:
            base.update({"t" + a: other[a] for a in p.METHODS})
    elif mod in ("L", "J") and other:
        base.update({"t" + a: other[a] for a in "IV"})
    return base


def preferred(i, n, nine):
    warm = min(5, n) if nine and n > 5 else 0
    if i < warm:
        return "WRHU"[i % 4]
    if n == 25:
        first = (
            ("W" * 10 + "R" * 8 + "H" * 4 + "U" * 3)
            if not nine
            else ("W" * 8 + "R" * 6 + "H" * 3 + "U" * 3)
        )
        return first[i - warm]
    return "WRHU"[i % 4]


class Ask:
    def __init__(self, models, science=False):
        self.models = models
        self.temp = 0.5 if science else 0.7
        self.cost = {"calls": 0, "prompt": 0, "generated": 0, "cut": 0}
        self.lock = threading.Lock()
        self.cache = {}

    def __call__(self, size, system, user, seed, max_tokens):
        check(
            size in (4, 9)
            and type(seed) is int
            and 0 <= seed < 2**63
            and 0 < max_tokens <= 2048,
            "generation arguments",
        )
        key = digest(pack((size, system, user, seed, max_tokens)))
        with self.lock:
            if key in self.cache:
                return self.cache[key]
        engine = self.models.large if size == 9 else self.models.small
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        try:
            response = engine.generate(
                messages,
                seed=seed,
                mode="base",
                temperature=self.temp,
                max_new_tokens=max_tokens,
            )
        except ValueError as e:
            if str(e) != "无可用上下文，最长 32768 token":
                raise
            response = {
                "finish_reason": "context",
                "text": "",
                "prompt_ids": [],
                "generated_ids": [],
            }
        reason = response["finish_reason"]
        check(reason in ("context", "eos", "length"), "bad finish")
        result = response["text"] if reason == "eos" else ""
        with self.lock:
            self.cost["calls"] += 1
            self.cost["prompt"] += len(response["prompt_ids"])
            self.cost["generated"] += len(response["generated_ids"])
            self.cost["cut"] += int(reason != "eos")
            self.cache[key] = result
        return result


def validate(rows, names):
    check(rows.keys() == names.keys(), "arm membership")
    for pair in rows.values():
        check(len(pair) == 2, "tail count")
        for m in pair:
            for k in ("ok", "need", "done", "wrong", "extra", "bad", "look"):
                check(type(m[k]) is int and m[k] >= 0, "metric")
            check(m["ok"] <= 1 and not (m["bad"] and m["ok"]), "success on failure")
    return rows


def execute(job, ctx, models, data):
    """ctx is specific to the earned development stage. No test row is used to draft."""
    from . import science

    src, mod, t = job["src"], job["module"], job["router"]
    proposal = mod in ("draft", "revise")
    ask = Ask(models, proposal)
    if proposal:
        seed = nonce("g10", src, mod, t)
        if mod == "draft":
            result = science.draft(ctx["records"], ask, seed)
        else:
            result = science.revise(ctx["records"], ctx["initial"], ask, seed)
            gate = p.gate(ctx["discovery"] + ctx["records"])
            gate["active"] = int(result["_stats"].get("active", 0))
            result["_gate"] = gate
        return result, ask.cost
    names = hints(job, ctx.get("own", {}), ctx.get("other", {}))
    check(names, "no arms")
    if src == "H":
        from . import ha

        rows, cost = ha.run(job, names, models)
    else:
        if src == "U":
            from . import uci

            rows = uci.run(job, names, ask)
        else:
            from . import worlds

            rows = worlds.run(job, names, ask, data)
        cost = ask.cost
    return validate(rows, names), cost
