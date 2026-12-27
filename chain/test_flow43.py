import json, tempfile, unittest, copy
from pathlib import Path
import audit_source as source
import probe
import flow43 as flow

FAIL = [s + "_" + str(i) for s, n in source.FAILED.items() for i in range(n)]


def rows_for(hit=True):
    test = {"tokenizer": [["ok", "stop", True]], "other_stop": [["ok", "stop", True]]}
    notes = [dict(size=s, client_stops=2, phase="original", synthetic=copy.deepcopy(test)) for s in "49"]
    for i, k in enumerate(probe.order(FAIL)[: 8 if hit else 16], 1):
        notes.append(dict(phase="original", index=i, module=k[:2], status="not_reproduced"))
    if hit:
        notes[2].update(
            status="mismatch",
            cause="unclosed",
            raw_class="unclosed",
            at_budget=False,
            matched=True,
            finish="stop",
            last="tokenizer",
            size="4",
            masks=dict(other="open_allowed", union="open_blocked"),
        )
        notes.extend(
            dict(size=s, client_stops=2, phase="aligned", synthetic=copy.deepcopy(test)) for s in "49"
        )
        notes.append(dict(phase="aligned", index=1, size="4", status="ok", finish="stop"))
    notes.append(
        dict(
            attempted=8 if hit else 16,
            witnesses=int(hit),
            mismatches=int(hit),
            other_errors=0,
            usage=flow.run.pp.usage(),
            process_gpuh=3.2,
            **(dict(paired_valid=1, stress_ok=True, paired_errors=0) if hit else {}),
        )
    )
    return notes


class TestGate(unittest.TestCase):
    def test_routes(self):
        self.assertEqual(flow.decision(rows_for(), FAIL), "core")
        self.assertEqual(flow.decision(rows_for(False), FAIL), "plain")
        n = rows_for()
        n[-3]["synthetic"]["other_stop"][0][-1] = False
        n[-1]["stress_ok"] = False
        self.assertEqual(flow.decision(n, FAIL), "plain")
        n = rows_for()
        n[-2].update(status="truncated", finish="length")
        n[-1]["paired_valid"] = 0
        self.assertEqual(flow.decision(n, FAIL), "plain")
        for key, val in [("matched", False), ("raw_class", "ok"), ("at_budget", True)]:
            n = rows_for()
            n[2][key] = val
            n[-1]["witnesses"] = int(probe.evidence(n[2]))
            self.assertEqual(flow.decision(n, FAIL), "plain")

    def test_invalid(self):
        for i, key, val in [
            (2, "module", "F9"),
            (2, "index", 2),
            (3, "status", "other_error"),
            (-2, "index", 9),
            (-1, "witnesses", 2),
            (-1, "paired_errors", 1),
        ]:
            n = rows_for()
            n[i][key] = val
            with self.assertRaises(ValueError):
                flow.decision(n, FAIL)
        for n in (rows_for()[1:], rows_for()[:-2] + rows_for()[-1:]):
            with self.assertRaises(ValueError):
                flow.decision(n, FAIL)

    def test_prior(self):
        with tempfile.TemporaryDirectory() as t:
            f = Path(t) / "out"
            note = rows_for()
            body = (
                "PROBE_BEGIN abc\n"
                + "".join("PROBE " + json.dumps(x) + "\n" for x in note)
                + "PROBE_END abc\n"
            )
            f.write_text("unrelated\n" + body)
            self.assertEqual(flow.prior(f, "abc"), note)
            with self.assertRaises(ValueError):
                flow.prior(f, "def")
            for bad in [body + body, body[:-6], body.splitlines()[0] + "\n"]:
                f.write_text(bad)
                with self.assertRaises(ValueError):
                    flow.prior(f, "abc")

    def test_pilot(self):
        jobs = flow.inventory("core")[3]
        self.assertEqual(len(jobs), 216)
        p = flow.pilot(jobs)
        self.assertEqual(len(p), 8)
        self.assertEqual({x[0] for x in p.values()}, {"A4", "D4", "E4", "F4", "F9"})
        self.assertEqual({x[1][:2] for x in p.values()}, set(flow.study.STRATA))
        self.assertEqual(len(flow.inventory("plain")[3]), 112)

    def test_no_old_writes(self):
        with tempfile.TemporaryDirectory() as t:
            scratch = Path(t).resolve()
            orig = scratch / "old"
            orig.mkdir()
            for bad in [orig, orig / "nested", scratch]:
                with self.assertRaises(ValueError):
                    flow.check_target(bad, orig, scratch / "models")
            flow.check_target(scratch / "new", orig, scratch / "models")
            self.assertEqual(list(orig.iterdir()), [])

    def test_masks_and_pilot(self):
        from types import SimpleNamespace as NS
        from unittest.mock import patch
        import guided

        self.assertTrue(flow.pilot_ok({"4": [2, 0], "9": [3, 0]}))
        self.assertFalse(flow.pilot_ok({"4": [2, 1], "9": [3, 0]}))
        self.assertFalse(flow.pilot_ok({"4": [2, 0], "9": [0, 0]}))
        v = NS(model=NS(_inspect=lambda p: ("f", 100, {4}), _tokenizer=lambda p: NS(eos_token_id=9)))
        plan = {"scope": "core", "model_root": "/oldmodels"}
        previous = guided.server_flags
        with patch.object(guided.dm, "_inspect9", return_value=("f", 100, {4})):
            with flow.config(v, plan):
                for size in "49":
                    path = guided.dm._folder(Path(plan["model_root"]), size)
                    argv = guided.server_flags(["--skip-tokenizer-init", "--model-path", str(path)])
                    self.assertEqual(
                        json.loads(argv[argv.index("--json-model-override-args") + 1]),
                        {"eos_token_id": [4, 9]},
                    )
        self.assertIs(previous, guided.server_flags)
        with flow.config(v, dict(plan, scope="plain")):
            self.assertIs(previous, guided.server_flags)

    def test_seal_guard(self):
        for name in ("core", "plain"):
            with self.assertRaisesRegex(ValueError, "receipt"):
                flow.suite(name).render({"status": "complete_after_retry"}, {}, {}, {})
