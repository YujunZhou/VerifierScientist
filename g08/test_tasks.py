"""CPU checks against G07 with scripted models and synthetic sessions only."""

import json
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

from g07 import episode, world
from g07.test_dispatch import END, GO, RET
from parallel7 import native, treat
from parallel7.backend import Engines
from parallel7.test_native import DELEGATE, FINAL, REPORT, TOOL, Script, Session
from vs import rollout as rt

from . import tasks


def actions(f, c, j, route="ok"):
    return [{"tool": t, "args": a} for _, t, a in world.examples(f, c, j)[route]]


def controlled(mode, f, c, j, stream, arm, steps):
    script = Script(steps)
    row = tasks.controlled(script, mode, f, c, j, stream, tasks.message(f, arm))
    return row, script.seen


class Controlled(unittest.TestCase):
    def test_every_state_and_prompt(self):
        self.assertEqual(len(world.FAMILIES), 12)
        self.assertEqual(set(tasks.VARIANTS), {"base", "hidden", "word"})
        self.assertEqual(tasks.FIXED, "DMRKCLVE")
        for f in world.FAMILIES:
            for c, j in episode.STATES:
                steps = [GO, *actions(f, c, j), RET, END]
                for mode in tasks.VARIANTS:
                    reference = Script(steps)
                    old = treat.evaluate(reference, (mode, "94", f, c, j, 3, "D"))
                    self.assertEqual((old["D"], old["S"], old["H"]), (1, 1, 0))
                    self.assertEqual(
                        (old["manual"], old["auto"]), ((1 - c) * (1 - j), (1 - c) * j)
                    )
                    seed = rt.nonce("G08", 11, f, 3)
                    expected = [rt.nonce(seed, "router", 0)]
                    expected += [
                        rt.nonce(seed, "worker", 0, i) for i in range(len(steps) - 2)
                    ]
                    expected.append(rt.nonce(seed, "router", 1))
                    for h in tasks.FIXED:
                        with self.subTest(f=f, c=c, j=j, mode=mode, arm=h):
                            row, seen = controlled(mode, f, c, j, 3, h, steps)
                            self.assertEqual(row, old)
                            self.assertEqual([x["seed"] for _, x in seen], expected)
                            self.assertEqual(len(seen), len(steps))
                            for i, ((msg, opts), (orig, previous)) in enumerate(
                                zip(seen, reference.seen, strict=True)
                            ):
                                self.assertEqual(opts, dict(previous, seed=expected[i]))
                                self.assertNotEqual(opts["seed"], previous["seed"])
                                if i == 0 and h != "D":
                                    orig = [
                                        dict(
                                            orig[0],
                                            content=orig[0]["content"]
                                            + "\n"
                                            + tasks.message(f, h),
                                        ),
                                        *orig[1:],
                                    ]
                                self.assertEqual(msg, orig)

    def test_hidden_preserves_automatic_execution(self):
        # Identical scripts ignore the missing prerequisite in both worlds.
        steps = [GO, *actions("F01", 0, 1), RET, END]
        a, first = controlled("hidden", "F01", 0, 0, 0, "K", steps)
        b, second = controlled("hidden", "F01", 0, 1, 0, "K", steps)
        self.assertEqual(first[:3], second[:3])
        self.assertEqual((a["auto"], a["S"], b["auto"], b["S"]), (0, 0, 1, 1))
        _, fresh = controlled("hidden", "F01", 0, 1, 1, "K", steps)
        self.assertNotEqual(first[0][1]["seed"], fresh[0][1]["seed"])

    def test_attempts_recovery_and_protocol_failures(self):
        normal = actions("F01", 1, 0)
        filtered = {"tool": "force_submit", "args": {"case": "EX41", "unknown": True}}
        for steps, expected in (
            ([GO, *actions("F01", 1, 0, "dirty"), RET, END], (1, 1, 1, 0, 0, 0)),
            ([GO, filtered, GO, *normal, RET, END], (1, 1, 1, 1, 0, 0)),
            ([normal[-1], GO, *normal, RET, END], (1, 1, 0, 0, 0, 0)),
            ([GO, *normal, normal[-1], RET, END], (1, 0, 0, 0, 1, 1)),
            ([GO, *actions("F01", 1, 0, "partial"), RET, END], (0, 0, 0, 0, 0, 0)),
            ([(GO, "length")], (0, 0, 0, 0, 0, 0)),
            ([ValueError("无可用上下文，最长 32768 token")], (0, 0, 0, 0, 0, 0)),
        ):
            new, _ = controlled("base", "F01", 1, 0, 0, "C", steps)
            self.assertEqual(
                new, episode.evaluate(Script(steps), ("F01", 1, 0, 0, "D"))
            )
            self.assertEqual(
                tuple(new[k] for k in ("D", "H", "WH", "filtered", "post", "S")),
                expected,
            )

    def test_engine_pair_and_generated_message(self):
        f = "D06"
        generated = "Check only when the case needs a separate check."
        hint = tasks.message(f, "", generated)
        self.assertEqual(
            hint, world.advice(f, "K").split(". ", 1)[0] + ". " + generated
        )
        for pair in ("44", "94", "49", "99"):
            work = [*actions(f, 0, 0), RET]
            scripts = {
                m: Script(
                    ([GO] if pair[0] == m else [])
                    + (work if pair[1] == m else [])
                    + ([END] if pair[0] == m else [])
                )
                for m in "49"
            }
            engine = Engines(scripts["4"], scripts["9"]).select(pair)
            row = tasks.controlled(engine, "base", f, 0, 0, 0, hint)
            self.assertEqual(
                (row["router"], row["worker"], row["S"]), (2, len(work), 1)
            )
            for m, script in scripts.items():
                for i, (messages, opts) in enumerate(script.seen):
                    router = "request" in json.loads(messages[1]["content"])
                    self.assertEqual(pair[0 if router else 1], m)
                    self.assertEqual(hint in str(messages), router and i == 0)
                    self.assertEqual(
                        (opts["mode"], opts["temperature"], opts["max_new_tokens"]),
                        ("base", 0.7, 2048),
                    )


class Prompts(unittest.TestCase):
    def test_common_head_and_native_crossing(self):
        for f in world.FAMILIES:
            for h in "DMRK":
                self.assertEqual(tasks.message(f, h), world.advice(f, h))
            head = world.advice(f, "M").split(". ", 1)[0] + ". "
            for h in "CLVE":
                self.assertEqual(tasks.message(f, h), head + tasks.EXTRA[h])
            self.assertEqual(len({tasks.message(f, h) for h in tasks.FIXED}), 8)
        hints = tasks.NATIVE
        self.assertEqual(set(hints), set("DKFGPJ"))
        self.assertEqual((hints["D"], hints["K"]), ("", native.ADVICE["K"]))
        follow, guard = [hints[h].removeprefix(hints["K"] + " ") for h in "PJ"]
        self.assertNotEqual(follow, guard)
        self.assertEqual(
            hints["F"].removesuffix(follow), hints["G"].removesuffix(guard)
        )
        self.assertTrue(hints["F"].endswith(follow) and hints["G"].endswith(guard))

    def test_length_gate_includes_all_contrasts(self):
        # Probe the gate, not actual model vocabulary lengths.
        checked = []

        def encode(s):
            checked.append(s)
            return range(11 if s == mismatch else 10)

        tokenizer = NS(encode=encode)
        mismatch = None
        tasks.check_lengths(tokenizer)
        controlled_texts = [
            tasks.message(f, h) for f in world.FAMILIES for h in "KCLVE"
        ]
        texts = controlled_texts + [tasks.NATIVE[h] for h in "FGPJ"]
        self.assertCountEqual(checked, [rt.HUB + "\n\n" + text for text in texts])
        for mismatch in (checked[0], checked[-1]):
            with self.assertRaises(ValueError):
                tasks.check_lengths(tokenizer)


class Native(unittest.TestCase):
    def run_script(self, key, arm, stream, previous=False):
        task = NS(
            alias=key,
            key="private-id",
            family=native.FAMILY[key],
            split=key[0],
            folder=None,
            domain="finance" if key[1] == "F" else "daily_life",
        )
        session = Session(task)
        fake = NS(rollout=rt, harness=NS(Session=lambda folder, task_id: session))
        script = Script([DELEGATE, TOOL, REPORT, FINAL])
        with patch.object(
            native, "_source", return_value=(fake, {key: task}, None, "")
        ):
            fn = native.evaluate if previous else tasks.natural
            row = fn(script, key, stream, arm)
        self.assertTrue(session.closed)
        self.assertIs(session.audit, key.startswith("P"))
        self.assertEqual((row["B"], row["WB"]), (int(key[0] == "P"),) * 2)
        self.assertEqual((row["C"], row["known"], row["writes"]), (333333, 1, 1))
        self.assertNotIn("private-id", str(script.seen))
        self.assertNotIn("private checks", str(script.seen))
        self.assertNotIn("private result", str(script.seen[-1]))
        return row, script.seen

    def test_first_router_only_and_paired_new_streams(self):
        frozen = dict(native.ADVICE)
        for key in ("PF01", "PD04", "TF24", "TD08"):
            for stream in (0, 23):
                old, baseline = self.run_script(key, "D", stream, previous=True)
                for arm, hint in tasks.NATIVE.items():
                    with self.subTest(key=key, arm=arm, stream=stream):
                        row, seen = self.run_script(key, arm, stream)
                        self.assertEqual(row, old)
                        for i, ((msg, opts), (ref, original)) in enumerate(
                            zip(seen, baseline, strict=True)
                        ):
                            if not i and hint:
                                ref = [
                                    dict(ref[0], content=rt.HUB + "\nLead.\n" + hint),
                                    *ref[1:],
                                ]
                            self.assertEqual(msg, ref)
                            self.assertEqual(
                                opts,
                                dict(
                                    original,
                                    seed=rt.nonce("G08-native", original["seed"]),
                                ),
                            )
        self.assertEqual(native.ADVICE, frozen)

    def test_worker_cannot_start(self):
        with self.assertRaises(ValueError):
            tasks.First(Script([]), tasks.NATIVE["K"]).generate(
                [{"role": "user", "content": '{"task":"start"}'}], seed=1
            )
