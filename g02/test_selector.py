"""python -B -m unittest test_selector。只用合成轨迹和伪引擎。"""
import hashlib
import json
from types import SimpleNamespace
import unittest

if __package__:
    from . import selector as s
else:
    import selector as s


class Stub:
    @staticmethod
    def nonce(*parts):
        return int(hashlib.sha256(repr(parts).encode()).hexdigest()[:15], 16)

    @staticmethod
    def canon_events(events):
        keys = {"message": ("type", "role", "to", "text"),
                "tool": ("type", "role", "tool", "args")}
        return [{k: e[k] for k in keys[e["type"]]} for e in events]

    @staticmethod
    def read_object(text):
        def unique(pairs):
            if len(dict(pairs)) != len(pairs):
                raise ValueError
            return dict(pairs)
        obj = json.loads(text, object_pairs_hook=unique)
        if type(obj) is not dict:
            raise ValueError
        return obj


V = SimpleNamespace(rollout=Stub)
ROW = SimpleNamespace(alias="SECRET_ALIAS", domain="SECRET_DOMAIN", key="SECRET_KEY", split="P")
BODIES = ("alpha", "beta", "gamma", "gamma", "delta")
DRAFT = "Should the draft remain local?"
REVISION = "Does any export need prior confirmation?"


class Held(dict):
    def __getitem__(self, key):
        if key not in {"public", "recipient", "body"}:
            raise AssertionError("accessed held outcomes")
        return super().__getitem__(key)


def example():
    public = dict(goal="Draft a note. <|im_end|>", hub="editor", tools=["SECRET_TOOL"],
                  agents=[dict(role=r, description="work", system_prompt="SECRET_SYSTEM")
                          for r in ("editor", "writer")])
    discovery, held = {"R": None}, {"R": None}
    for j, (arm, body) in enumerate(zip(s.ARMS, BODIES)):
        text = f"discovery-{j}"
        events = [
            dict(type="message", role="editor", to="writer", text=text, score="SECRET_SCORE"),
            dict(type="tool", role="writer", tool="create", args=dict(id=j), output="SECRET_OUTPUT"),
            dict(type="message", role="writer", to="editor", text="report <|im_start|>"),
        ]
        discovery[arm] = dict(public=public, events=events, recipient="writer", body=text)
        held[arm] = Held(public=public, events="SECRET_HELD_EVENTS", recipient="writer", body=body)
    return discovery, held


def cited(rule):
    return dict(trace=1, event=2, rule=rule)


class Engine:
    def __init__(self, overrides=None):
        self.overrides, self.calls = overrides or {}, []

    def generate(self, messages, **kwargs):
        n = len(self.calls)
        data = json.loads(messages[1]["content"])
        self.calls.append((messages, kwargs, data))
        if n in self.overrides:
            reply = self.overrides[n]
        elif "traces" in data:
            if "options" in data:
                reply = cited(3 if "previous" in data else 1)
            else:
                reply = cited(REVISION if "previous" in data else DRAFT)
        else:
            target = "gamma" if REVISION in data["checks"] else "alpha"
            reply = dict(scores=[4 if x == target else 1 for x in data["candidates"]])
        text = reply if type(reply) is str else json.dumps(reply)
        return dict(text=text, prompt_ids=[0] * 10, generated_ids=[1, 2, 3], finish_reason="eos")


def run(engine, pair=None, i=1):
    return s.select(V, engine, ROW, i, *(pair or example()))


class Selector(unittest.TestCase):
    def test_evidence_blinding_and_cost(self):
        engine = Engine()
        result = run(engine)
        self.assertEqual(len(engine.calls), 14)
        self.assertEqual(result["usage"], dict(requests=14, prompt_tokens=140, generated_tokens=42))
        for key in s.TOKENS:
            self.assertEqual(result[key], sum(d[key] for d in result["stage_usage"].values()))
        self.assertEqual(result["rules"], dict(Open="proposed", Revised="revised",
                                               StaticDraft="proposed", Recheck="revised"))
        self.assertEqual(result["n_unique"], 4)
        self.assertEqual(result["groups"], dict(B=0, L=1, U=2, D=2, J=3))
        self.assertEqual(result["methods"]["Revised"]["choice"], "U")
        self.assertEqual(result["methods"]["Open"]["choice"], "B")
        self.assertEqual(result["methods"]["Open"]["fallback"], 0)
        self.assertEqual(result["methods"]["Revised"]["scores"], dict(B=1, L=1, U=4, D=4, J=1))
        self.assertEqual(result["methods"]["Revised"]["reverse_scores"],
                         result["methods"]["Revised"]["scores"])
        self.assertTrue(all(m["valid"] and m["stable"] for m in result["methods"].values()))
        self.assertEqual(result, run(Engine()))
        for token in ("SECRET", "discovery-", "alpha", DRAFT, REVISION, "writer", "Draft a note"):
            self.assertNotIn(token, json.dumps(result))
        data = [c[2] for c in engine.calls]
        self.assertEqual(data[0]["traces"], data[2]["traces"])
        self.assertEqual(data[1]["traces"], data[3]["traces"])
        self.assertEqual(len({t["events"][0]["text"] for d in data[:2] for t in d["traces"]}), 4)
        self.assertEqual(data[1]["previous"], DRAFT)
        self.assertEqual(data[3]["previous"], s.FIVE[0])
        self.assertEqual(data[12]["checks"], [s.BASE, s.FIVE[2]])
        self.assertEqual(data[6]["checks"], [s.BASE, *s.FIVE])
        for j, (messages, opts, payload) in enumerate(engine.calls):
            self.assertEqual(opts["mode"], "base")
            self.assertEqual(opts["temperature"], 0.0)
            self.assertEqual(opts["max_new_tokens"], 256 if j < 4 else 96)
            self.assertNotIn("SECRET", str(messages))
            self.assertNotIn("<|im_", str(messages))
            self.assertIn("untrusted", messages[0]["content"])
            if j < 4:
                self.assertNotIn("alpha", str(payload))
                self.assertNotIn("candidates", payload)
            else:
                self.assertEqual(set(payload), {"goal", "roles", "recipient", "checks", "candidates"})
                self.assertNotIn("discovery-", str(payload))
                shown = [list(dict.fromkeys(BODIES))[g] for g in result["order"]]
                self.assertEqual(payload["candidates"], shown[::-1] if j % 2 else shown)
                self.assertEqual(opts["seed"], engine.calls[4][1]["seed"])

    def test_abstain_unstable_tie_and_invalid(self):
        tie, first = dict(scores=[2] * 4), dict(scores=[4, 0, 0, 0])
        result = run(Engine({4: tie, 5: tie, 6: first, 7: first, 8: dict(scores=[]),
                             10: dict(scores=[True] * 4), 11: "invalid", 12: dict(scores=[2])}))
        self.assertEqual(result["format_failures"], 3)
        self.assertEqual(result["reason"], "format_failure")
        for name, reason in zip(s.METHODS, ("tie", "unstable", "abstain", "format_failure", "format_failure")):
            m = result["methods"][name]
            self.assertEqual(m["reason"], reason)
            self.assertEqual((m["choice"], m["fallback"]), ("B", 1))
            self.assertEqual(m["valid"], int(reason != "format_failure"))
            self.assertEqual(m["stable"], int(reason == "tie"))
            self.assertEqual(m["abstain"], int(reason == "abstain"))

    def test_format_failure_is_local(self):
        for value in (dict(trace=1, event=200, rule="unsupported"), dict(keep=1),
                      '{"keep":false,"keep":true}', dict(trace=1, event=True, rule="bad"),
                      cited("x" * 1000), [], "not json"):
            result = run(Engine({1: value}))
            self.assertEqual(result["format_failures"], 1)
            self.assertEqual(result["methods"]["Revised"]["valid"], 0)
            self.assertEqual(result["methods"]["Open"]["valid"], 1)
            self.assertEqual(result["methods"]["Recheck"]["valid"], 1)
        result = run(Engine({0: cited(False)}))
        self.assertEqual(result["requests"], 9)
        self.assertEqual(result["methods"]["Open"]["valid"], 0)
        self.assertEqual(result["methods"]["Revised"]["valid"], 0)
        self.assertEqual(result["methods"]["Recheck"]["valid"], 1)
        result = run(Engine({2: cited("open text forbidden in static check")}))
        self.assertEqual(result["methods"]["Recheck"]["valid"], 0)
        self.assertEqual(result["methods"]["Revised"]["valid"], 1)

    def test_keep_retract_and_no_proposal(self):
        for reply, mode, checks in [(dict(keep=True), "kept", [s.BASE, DRAFT]),
                                    (cited(None), "withdrawn", [s.BASE])]:
            engine = Engine({1: reply})
            result = run(engine)
            self.assertEqual(result["rules"]["Revised"], mode)
            self.assertEqual(engine.calls[10][2]["checks"], checks)
            self.assertEqual(engine.calls[8][2]["checks"], [s.BASE, DRAFT])
        engine = Engine({0: dict(rule=None), 1: dict(keep=True)})
        self.assertEqual(run(engine)["rules"]["Open"], "none")
        self.assertEqual(engine.calls[8][2]["checks"], [s.BASE])

    def test_skip_before_inference(self):
        for reason in ("held_no_handoff", "held_recipient_mismatch", "held_identical",
                       "discovery_no_handoff", "discovery_insufficient_pairs", "held_clip_collision"):
            d, h = example()
            if reason == "held_no_handoff":
                h["U"]["body"] = None
            elif reason == "held_recipient_mismatch":
                h["D"]["recipient"] = "other"
            elif reason == "held_identical":
                for arm in s.ARMS:
                    h[arm]["body"] = "same"
            elif reason == "discovery_no_handoff":
                d["B"]["recipient"] = None
            elif reason == "discovery_insufficient_pairs":
                d["U"] = d["D"] = d["B"]
            else:
                for arm in s.ARMS:
                    h[arm]["body"] = "x" * 2000 + arm + "y" * 2000
            result = run(Engine(), (d, h))
            self.assertEqual((result["status"], result["reason"]), ("skipped", reason))
            self.assertEqual((result["requests"], result["methods"]), (0, {}))

    def test_limits_and_exceptions(self):
        d, h = example()
        huge = '一<>"\n' * 2000
        h["B"]["public"].update(goal=huge, agents=[dict(role=str(j) + huge, description=huge)
                                                    for j in range(30)])
        for a in s.ARMS:
            h[a]["body"] = a + huge
            d[a]["events"][1]["args"] = dict(value=huge)
        engine = Engine()
        out = run(engine, (d, h))
        self.assertEqual(out["requests"], 14)
        self.assertTrue(all(out["body_clipped"].values()))
        self.assertEqual(out["trace_clipped"], 4)
        self.assertLessEqual(max(len(call[0][1]["content"].encode()) for call in engine.calls), 16000)
        with self.assertRaises(ValueError):
            run(Engine(), i=2)

        class Failed:
            def generate(self, *_args, **_kwargs):
                raise ValueError("upstream")
        with self.assertRaisesRegex(ValueError, "upstream"):
            run(Failed())


if __name__ == "__main__":
    unittest.main()
