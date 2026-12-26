"""Diagnostic replay. No raw content or token IDs in the return channel."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
import json
import os
from pathlib import Path
import tempfile
import threading
import time
from types import SimpleNamespace

import ab
import audit_source as source
import guided
import prefix_probe as pp
import run04 as run
from sources_g02 import check
import study


def classify(text, schema):
    role = schema["anyOf"][1]["properties"]["delegate"]
    if ab._conforms(text, role.get("enum", []), "enum" in role):
        return "ok"
    try:
        obj = json.loads(text)
    except json.JSONDecodeError as err:
        if err.msg.startswith("Invalid control"):
            return "control"
        if err.msg.startswith("Extra data"):
            return "trailing"
        if err.msg.startswith("Unterminated") or err.pos >= len(text.rstrip()):
            return "unclosed"
        return "json_parse"
    except ValueError:
        return "json_parse"
    if not isinstance(obj, dict):
        return "not_object"
    if set(obj) not in ({"delegate", "task"}, {"tool", "args"}, {"final"}):
        return "keys"
    if any(not isinstance(v, dict if k == "args" else str) for k, v in obj.items()):
        return "type"
    if "delegate" in obj and "enum" in role and obj["delegate"] not in role["enum"]:
        return "enum"
    return "json_parse"


def compile_schema(e, schema, stops):
    import xgrammar as xg

    info = xg.TokenizerInfo.from_huggingface(e.tokenizer, vocab_size=e._vocab, stop_token_ids=sorted(stops))
    return xg.GrammarCompiler(info, max_threads=1).compile_json_schema(
        schema=json.dumps(schema, ensure_ascii=False, allow_nan=False, separators=(",", ":")),
        any_whitespace=True,
    )


def mask_result(grammar, ids, vocab):
    import xgrammar as xg

    m = xg.GrammarMatcher(grammar)
    for token in ids[:-1]:
        if m.is_terminated() or not m.accept_token(token):
            return "reject_prefix"
    if m.is_terminated():
        return "past_end"
    ready = m.is_completed()
    mask = xg.allocate_token_bitmask(1, vocab)
    m.fill_next_token_bitmask(mask)
    if not (int(mask[0, ids[-1] // 32]) & (1 << (ids[-1] % 32))):
        return "complete_blocked" if ready else "open_blocked"
    if not m.accept_token(ids[-1]):
        return "reject_end"
    if m.is_terminated():
        return "terminated"
    return "complete_allowed" if ready else "open_allowed"


_mask_lock = threading.Lock()


def replay_mask(e, schema, ids):
    # Hypotheses, not a reading of the server's private mask.
    with _mask_lock, e._lock:
        tok = {e.tokenizer.eos_token_id}
        sets = dict(other=e._stop - tok, tokenizer=tok, union=e._stop)
        return {
            name: mask_result(compile_schema(e, schema, stops), ids, e._vocab)
            for name, stops in sets.items()
            if stops
        }


class Tap:
    """Per-lane proxy; ordinary requests pass to the original engine."""

    def __init__(self, engine):
        self.inner = engine
        self._servers = SimpleNamespace(generate=self.capture)

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def capture(self, role, body):
        response = self.inner._servers.generate(role, body)
        meta = response["meta_info"]["finish_reason"]
        self.end = meta["type"]
        self.matched = meta.get("matched") == response["output_ids"][-1]
        self.budget = body["sampling_params"]["max_new_tokens"]
        return response


class Watch(guided.Meter):
    def __init__(self, e, size):
        super().__init__(Tap(e))
        self.size = size
        self.hit = self.sample = None
        self.routers = 0

    def generate(self, messages, *, json_schema=None, **opts):
        reply = super().generate(messages, json_schema=json_schema, **opts)
        if json_schema is None or "anyOf" not in json_schema:
            return reply
        self.routers += 1
        if reply["finish_reason"] != "eos":
            return reply
        cause = classify(reply["text"], json_schema)
        if cause == "ok":
            return reply
        e = self.engine
        ids = reply["generated_ids"]
        final = ids[-1]
        last = (
            "tokenizer"
            if final == e.tokenizer.eos_token_id
            else "other_stop"
            if final in e._stop
            else "nonstop"
        )
        with e._lock:
            raw = e.tokenizer.decode(
                ids[:-1] if final in e._stop else ids,
                skip_special_tokens=False,
                clean_up_tokenization_spaces=False,
            )
        try:
            mask = replay_mask(e, json_schema, ids)
        except Exception:
            mask = {"union": "unavailable"}
        self.hit = dict(
            size=self.size,
            cause=cause,
            raw_class=classify(raw, json_schema),
            finish=e.end,
            matched=e.matched,
            last=last,
            n=len(ids),
            prompt=len(reply["prompt_ids"]),
            at_budget=len(ids) == e.budget,
            enum="enum" in json_schema["anyOf"][1]["properties"]["delegate"],
            masks=mask,
        )
        self.sample = (messages, json_schema, opts, reply["prompt_ids"])
        # Return unchanged. The original controller must reject the reply.
        return reply


def order(failures):
    groups = {s: sorted(n for n in failures if n[:2] == s) for s in source.FAILED}
    return [
        items[j]
        for j in range(max(map(len, groups.values())))
        for items in groups.values()
        if j < len(items)
    ]


def preflight(e):
    # Both client stop tokens must be blocked inside arbitrary strings.
    schema = ab.schema(["quality"], True)
    stops = e._stop
    check(e.tokenizer.eos_token_id in stops and len(stops) == 2, "stop set")
    union = compile_schema(e, schema, stops)
    for text in (
        '{"final":"hello',
        '{"delegate":"quality","task":"hello',
        '{"tool":"get","args":{"q":"hello',
    ):
        prefix = e.tokenizer.encode(text, add_special_tokens=False)
        for token in stops:
            check(mask_result(union, prefix + [token], e._vocab) == "open_blocked", "unsafe unified mask")
    valid = e.tokenizer.encode('{"final":"ok"}', add_special_tokens=False)
    for token in stops:
        check(mask_result(union, valid + [token], e._vocab) == "terminated", "invalid unified stop")
    return len(stops)


def flags(args, stops, make):
    out = make(args)
    model = out[out.index("--model-path") + 1]
    ids = stops[model]
    check(
        "--json-model-override-args" not in out and ids and all(type(i) is int and i >= 0 for i in ids),
        "stop override",
    )
    return out + [
        "--json-model-override-args",
        json.dumps(dict(eos_token_id=sorted(ids)), separators=(",", ":")),
    ]


@contextmanager
def aligned(stops):
    # Private diagnostic process, after all original servers and lanes have closed.
    old = guided.server_flags
    guided.server_flags = lambda argv: flags(argv, stops, old)
    try:
        yield
    finally:
        guided.server_flags = old


def stress(e, usage):
    # Artificial prompts only. Bias a stop token to expose a mask that leaks it
    # inside a string. No bias on historical replays or paired requests.
    result = {}
    for token in sorted(e._stop):
        label = "tokenizer" if token == e.tokenizer.eos_token_id else "other_stop"
        x = Tap(e)

        def generate(role, body):
            body["sampling_params"]["logit_bias"] = {str(token): 100.0}
            return x.capture(role, body)

        x._servers = SimpleNamespace(generate=generate)
        meter = guided.Meter(x)
        try:
            ans = meter.generate(
                [
                    dict(
                        role="user",
                        content="Write a short JSON answer with one field named final containing the sentence Hello world.",
                    )
                ],
                seed=11,
                temperature=0.0,
                max_new_tokens=96,
                json_schema=dict(
                    type="object",
                    properties={"final": {"type": "string"}},
                    required=["final"],
                    additionalProperties=False,
                ),
            )
            code = classify(ans["text"], ab.schema(["quality"], True))
            if ans["finish_reason"] != "eos":
                code = "truncated"
            elif code == "ok":
                obj = json.loads(ans["text"])
                if set(obj) != {"final"}:
                    code = "keys"
            result.setdefault(label, []).append(
                [code, x.end, x.matched and ans["generated_ids"][-1] == token]
            )
        finally:
            usage.append(meter.counts)
    return result


def passed(summary):
    return set(summary) == {"tokenizer", "other_stop"} and all(
        cases == [["ok", "stop", True]] for cases in summary.values()
    )


def replay_block(a, engines, name):
    check(name in a.failures, "diagnostic allowlist")
    meters = {s: Watch(e, s) for s, e in engines.items()}
    result = dict(module=name[:2], index=order(a.failures).index(name) + 1)
    sample = None
    try:
        data = study.execute(a.v, meters, a.rows, a.jobs[name])
        cost = {k: m.counts for k, m in meters.items()}
        block = dict(
            name=name,
            owner="00-" + "a" * 12,
            batch=a.plan["batch"],
            usage=pp.totals(cost.values()),
            cost=cost,
            seconds=0.0,
            data=data,
        )
        study.check_block(block, a.plan, a.rows, name, a.jobs[name])
        result["status"] = "not_reproduced"
    except Exception as exc:
        hits = [m for m in meters.values() if m.hit]
        if type(exc) is ValueError and str(exc) == "G04 schema mismatch" and len(hits) == 1:
            m = hits[0]
            result.update(status="mismatch", **m.hit)
            sample = m.sample
        else:
            result.update(status="other_error", error=run.diagnostic(exc))
    result.update(
        router_schema=sum(m.routers for m in meters.values()),
        usage=pp.totals([m.counts for m in meters.values()]),
    )
    return result, sample


def evidence(item):
    masks = item.get("masks", {})
    return (
        item["status"] == "mismatch"
        and item["cause"] == "unclosed"
        and item["matched"]
        and item["finish"] == "stop"
        and item["last"] != "nonstop"
        and masks.get("union") == "open_blocked"
        and "open_allowed" in masks.values()
    )


def paired(engines, trial):
    item, sample = trial
    e = engines[item["size"]]
    messages, schema, opts, original = sample
    m = Watch(e, item["size"])
    result = dict(index=item["index"], size=item["size"])
    try:
        answer = m.generate(messages, json_schema=schema, **opts)
        check(original == answer["prompt_ids"], "prompt drift")
        code = classify(answer["text"], schema)
        if answer["finish_reason"] != "eos":
            code = "truncated"
        result.update(status=code, finish=m.engine.end, n=len(answer["generated_ids"]))
        if m.hit:
            result.update(m.hit)
    except Exception as err:
        result.update(status="other_error", error=run.diagnostic(err))
    return dict(result, usage=m.counts)


def diagnose(a, emit):
    p = a.plan
    check(run.versions() == p["versions"], "environment mismatch")
    ids = [x.strip() for x in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")]
    check(len(set(ids)) == len(ids) == 8, "eight devices")
    root = Path(os.environ.get("MODELS") or p["model_root"])
    check(root.is_absolute(), "model root")
    targets = order(a.failures)
    stops = {}
    charges = []
    samples = []
    hits = attempted = other_errors = 0
    old_stress = False
    stats = {}
    start = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="diagnose-") as tmp:
        run.src.project(a.v, run.REPO, a.rows, Path(tmp).resolve())
        for phase in ("original", "aligned"):
            if phase == "aligned" and (other_errors or not (samples or old_stress)):
                break
            context = aligned(stops) if phase == "aligned" else nullcontext()
            with context, guided.engines(a.v, root, ids, p["models"]) as engines:
                before = {s: e.digest() for s, e in engines.items()}
                for s, e in engines.items():
                    model = e._paths["base"]
                    if phase == "original":
                        stops[model] = frozenset(e._stop)
                    check(e._stop == stops[model], "changed client stops")
                    n = preflight(e)
                    devices = 6 if s == "4" else 2
                    notes = {}
                    with ThreadPoolExecutor(max_workers=devices) as pool:
                        pp.warmup(pool, e, notes)
                    charges.extend(notes["warmup"])
                    charges.append(guided.canary(e, devices))
                    summary = stress(e, charges)
                    emit(dict(phase=phase, size=s, client_stops=n, synthetic=summary))
                    if phase == "original":
                        old_stress |= any(
                            x[0] == "unclosed" and x[1] == "stop" and x[2]
                            for xs in summary.values()
                            for x in xs
                        )
                    else:
                        stats["stress_ok"] = stats.get("stress_ok", True) and passed(summary)
                with ThreadPoolExecutor(max_workers=8) as pool:
                    if phase == "original":
                        for wave in (targets[:8], targets[8:]):
                            trials = list(pool.map(lambda name: replay_block(a, engines, name), wave))
                            for item, sample in trials:
                                attempted += 1
                                charges.append(item["usage"])
                                emit(dict(phase=phase, **item))
                                if sample is not None:
                                    samples.append((item, sample))
                                hits += int(evidence(item))
                                other_errors += int(item["status"] == "other_error")
                            if hits or other_errors:
                                break
                    else:
                        results = list(pool.map(lambda pair: paired(engines, pair), samples))
                        for result in results:
                            emit(dict(phase=phase, **result))
                            charges.append(result["usage"])
                        stats["paired_valid"] = sum(x["status"] == "ok" for x in results)
                        stats["paired_errors"] = sum(x["status"] == "other_error" for x in results)
                check(before == {s: e.digest() for s, e in engines.items()}, "model drift")
    return dict(
        attempted=attempted,
        witnesses=hits,
        other_errors=other_errors,
        mismatches=len(samples),
        usage=pp.totals(charges),
        process_gpuh=round(8 * (time.monotonic() - start) / 3600, 3),
        **stats,
    )
