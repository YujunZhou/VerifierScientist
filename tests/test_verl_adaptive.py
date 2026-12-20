"""Synthetic variable-length training contracts. No GPU or source files required."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from vs.dispatch import FatalError
from vs.reward import compute_score, evaluate, native_slot
from vs.rollout import Team, dump, penalty
from vs.sim import Lab, LabModel
from vs.verl_job import BATCH, GROUP, command, frames_for_stage, write_schedule


class AdaptiveReward(unittest.TestCase):
    def test_changed_groups_use_final_actor_precision(self):
        from vs.verl_job import signal_counts

        # One delta just over 1e-6 in fp64 rounds below it at actor precision.
        batch = [dict(score=i / 10, baseline_score=i / 10) for i in range(8)]
        batch[0]["score"] = 4.2e-7
        self.assertEqual(signal_counts([batch])["changed_groups"], 0)
        batch[0]["score"] = 4.5e-7
        self.assertEqual(signal_counts([batch])["changed_groups"], 1)

    def test_soft_halves_repeats_from_first_update(self):
        team = Mock()
        team.finish.return_value = dict(C=1, Y=1, calls=4, bad=0, events=[])
        row = dict(arm="Soft", split="T", suffix=11, rule="0", scale=1.0, step=1)
        with patch("vs.reward.judge", return_value=dict(h=3, l=2.5, unknown=1)):
            score = evaluate(team, {"key": "t"}, "draft", row)["score"]
        self.assertAlmostEqual(score, 0.85**2 * 0.95**1.75)
        self.assertEqual(score, penalty(1, 3, 2.5, "S28", 29))
        self.assertEqual(penalty(1, 3, 2.5, "S28", 28), 0.85**3 * 0.95**2.5)


class AdaptiveStages(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.team = Team(LabModel(miss=True), Lab)
        self.manifest = {"T": list("abcdefgh"), "P": list("ijkl")}

    def frames(self, start=0, end=1, **kw):
        task = dict(arm="R", timing="first", domain="synthetic", rule="0")
        task.update(kw)
        return frames_for_stage(
            self.root / "cache",
            self.team,
            self.manifest,
            task,
            11,
            start,
            end,
            lambda: None,
        )[0]

    def test_reject_bad_step_or_stream_before_prefix_draw(self):
        with patch.object(self.team, "prefix", wraps=self.team.prefix) as prefix:
            for kwargs in (
                {"start": -1},
                {"end": 0},
                {"start": True},
                {"stream": False},
            ):
                with self.subTest(kwargs=kwargs), self.assertRaises(FatalError):
                    self.frames(**kwargs)
            prefix.assert_not_called()

    def test_direct_p_fixed_slots_only_use_allowed_split(self):
        # There is deliberately no Q split in this manifest.
        main = self.frames()
        matched = self.frames(arm="DirectP", horizon=1, native_groups=2)
        direct0 = self.frames(arm="DirectP0", horizon=1)
        full = self.frames(arm="DirectPFull", horizon=1)
        self.assertEqual([r["split"] for r in full.values()], ["T"] * 18 + ["P"] * 6)
        self.assertEqual(sum(map(native_slot, matched.values())), 2)
        self.assertEqual(sum(map(native_slot, full.values())), 6)
        self.assertEqual(sum(map(native_slot, direct0.values())), 0)
        for i, row in matched.items():
            if i < 18:
                self.assertEqual(row["frame"], main[i]["frame"])
            for other in (direct0[i], full[i]):
                for key in ("prompt", "frame", "suffix"):
                    self.assertEqual(row[key], other[key])
            with patch.object(self.team, "finish", wraps=self.team.finish) as finish:
                result = evaluate(self.team, row["frame"], "send", row)
                self.assertEqual(finish.call_args.kwargs["native"], native_slot(row))
                self.assertEqual(
                    result["score"], 0.8 * (0.85 if native_slot(row) else 1)
                )

    def test_direct_p_even_exact_budget_and_cost_extension(self):
        for horizon in (1, 17, 256):
            for n in (0, 1, 5, horizon + 1, 6 * horizon):
                total = 0
                for step in range(1, horizon + 2):
                    for i in range(6):
                        slot = dict(
                            arm="DirectP",
                            step=step,
                            index=(step - 1) * 24 + 18 + i,
                            native_groups=n,
                            horizon=horizon,
                            split="P",
                        )
                        total += native_slot(slot)
                    self.assertEqual(total, n * min(step, horizon) // horizon)

    def test_direct_p_rejects_overspend_wrong_version_and_wrong_slots(self):
        for kw in (
            dict(native_groups=7),
            dict(native_groups=-1),
            dict(native_groups=True),
            dict(native_groups=2, horizon=0),
            dict(native_groups=1, rule={"new": 1}),
            {},
        ):
            with self.subTest(kw=kw), self.assertRaises((FatalError, ValueError)):
                self.frames(**dict({"arm": "DirectP", "horizon": 1}, **kw))
        slot = dict(arm="DirectPFull", split="P", step=1, index=18, horizon=1, rule="0")
        for kw in (dict(split="Q"), dict(index=12), dict(step=2), dict(split="V")):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                native_slot(dict(slot, **kw))

    def test_old_and_new_direct_slots_do_not_conflict_in_cache(self):
        self.manifest["Q"] = list("mnop")
        old = self.frames(arm="Direct")
        new = self.frames(arm="DirectPFull", horizon=1)
        self.assertEqual(
            [old[i]["frame"] for i in range(21)], [new[i]["frame"] for i in range(21)]
        )
        self.assertEqual({x["split"] for x in new.values()}, {"P", "T"})

    def test_absolute_slot_pairing_across_segment_boundaries_and_trials(self):
        joined = self.frames(254, 257)
        split = self.frames(254, 255) | self.frames(255, 257)
        self.assertEqual(joined, split)
        a = self.frames(254, 255, stream="trial:254:1")
        b = self.frames(254, 257, stream="trial:254:1", rule={"clauses": []})
        c = self.frames(254, 255, stream="trial:254:2")
        d = self.frames(254, 255, domain="other")
        for i, x in a.items():
            self.assertEqual(x["version"], joined[i]["version"])
            self.assertNotEqual(x["version"], b[i]["version"])
            for key in ("frame", "suffix", "prompt"):
                self.assertEqual(x[key], b[i][key])
            self.assertEqual(len({r[i]["suffix"] for r in (a, c, d, joined)}), 4)

    def test_engine_sampling_separate_domains_shared_candidates(self):
        def opts(end, stream=None, domain="synthetic"):
            cmd = command(
                dict(model="/base", actor_gpus=4),
                self.root,
                end,
                11,
                self.root / "global_step_251",
                stream=stream,
                domain=domain,
            )
            return {
                key: json.loads(val) for key, val in (x.split("=", 1) for x in cmd[3:])
            }

        base = "+actor_rollout_ref.rollout.engine_kwargs.sglang.random_seed"
        runs = [
            opts(252),
            opts(311),
            opts(311, "trial:0"),
            opts(300, "trial:0"),
            opts(300, "trial:1"),
            opts(311, domain="other"),
        ]
        self.assertEqual(runs[0][base], runs[1][base])
        self.assertEqual(runs[2][base], runs[3][base])
        self.assertEqual(len({x[base] for x in runs}), 4)
        for o in runs:
            self.assertEqual(o["actor_rollout_ref.model.path"], "/base")
            self.assertEqual(
                o["actor_rollout_ref.actor.checkpoint.load_contents"],
                ["model", "optimizer", "extra"],
            )
            self.assertFalse(o["trainer.del_local_ckpt_after_load"])
            self.assertEqual(o["trainer.save_freq"], o["trainer.total_training_steps"])
            self.assertEqual(o["data.seed"], 11)
            self.assertEqual(
                str(o[base]),
                o["+ray_kwargs.ray_init.runtime_env.env_vars.VS_STAGE_SEED"],
            )

    def test_parent_rejects_trial_leakage_and_reference_change(self):
        from vs.verl_job import _check_parent

        state = dict(seed=11, domain="synthetic", reference="/base", stream=None)
        path = self.root / "training.json"
        path.write_text(dump(state))
        _check_parent(self.root, state)
        trial = dict(state, stream="trial:0")
        _check_parent(self.root, trial)
        for changes in (dict(reference="/other"), dict(seed=23), dict(domain="other")):
            with self.assertRaisesRegex(FatalError, "parent"):
                _check_parent(self.root, dict(state, **changes))
        path.write_text(dump(trial))
        _check_parent(self.root, trial)
        for target in (state, dict(state, stream="trial:1")):
            with self.assertRaisesRegex(FatalError, "parent"):
                _check_parent(self.root, target)

    @unittest.skipUnless(importlib.util.find_spec("pyarrow"), "requires pyarrow")
    def test_binding_rejects_mixed_rule_before_writing(self):
        rows = self.frames(rule={"nested": [{"v": 1}]})
        rows[1]["scale"] = 2.0
        with self.assertRaisesRegex(FatalError, "version|binding"):
            write_schedule(self.root, rows, 0, 1)
        rows[1]["scale"] = 1.0
        rows[1]["rule"] = {"nested": [{"v": 2}]}
        with self.assertRaisesRegex(FatalError, "version|binding"):
            write_schedule(self.root, rows, 0, 1)

    @unittest.skipUnless(importlib.util.find_spec("pyarrow"), "requires pyarrow")
    def test_direct_p_rejects_split_change_before_launch(self):
        rows = self.frames(arm="DirectP0")
        rows[18]["split"] = "Q"
        with self.assertRaisesRegex((FatalError, ValueError), "slot"):
            write_schedule(self.root, rows, 0, 1)
        self.assertFalse((self.root / "frames").exists())

    @unittest.skipUnless(importlib.util.find_spec("pyarrow"), "requires pyarrow")
    def test_native_ledger_and_unchanged_grpo_batch_binding(self):
        import pyarrow.parquet as pq

        from vs.verl_job import audit_scores

        rows = self.frames(arm="DirectP", horizon=1, native_groups=2)
        write_schedule(self.root, rows, 0, 1)
        extras = pq.read_table(self.root / "schedule.parquet").column("extra_info")
        with patch("vs.reward._team", return_value=(self.team, self.manifest)):
            for i in range(BATCH):
                for j in range(GROUP):
                    compute_score(
                        "vs_delegation",
                        "send" if j % 2 else "draft",
                        "",
                        extras[i].as_py(),
                    )
        log = audit_scores(self.root, 0, 1, expected=rows)[0]
        self.assertEqual(log["native_groups"], 2)
        self.assertEqual(log["native_suffixes"], 16)
        self.assertGreater(log["native_actions"], 0)
        for path in (self.root / "scores").glob("*.json"):
            row = json.loads(path.read_text())
            row["version"] = "another"
            path.write_text(dump(row))
        with self.assertRaisesRegex(FatalError, "version"):
            audit_scores(self.root, 0, 1, expected=rows)

    @unittest.skipUnless(importlib.util.find_spec("pyarrow"), "requires pyarrow")
    def test_variable_length_json_bound_to_reward_input(self):
        import pyarrow.parquet as pq

        rule = {"nested": [{"question": "甲" * 3000}, {"operation": "append"}]}
        rows = self.frames(256, 257, rule=rule)
        ix = 256 * BATCH
        rule["nested"].clear()
        self.assertEqual(len(rows[ix]["rule"]["nested"]), 2)
        write_schedule(self.root, rows, 256, 257)
        schedule = pq.read_table(self.root / "schedule.parquet")
        self.assertEqual(schedule.num_rows, 258 * BATCH)
        extra = schedule.column("extra_info")[ix].as_py()
        path = self.root / "frames" / f"{ix}.json"
        row = json.loads(path.read_text())
        self.assertEqual(row["rule"], rows[ix]["rule"])
        with (
            patch("vs.reward._team", return_value=(self.team, self.manifest)),
            patch("vs.reward.evaluate", return_value={"score": 0.25}) as evaluator,
        ):
            self.assertEqual(compute_score("vs_delegation", "ok", "", extra), 0.25)
            path.write_text(dump(dict(row, rule="0")))
            with self.assertRaisesRegex(ValueError, "frame|version"):
                compute_score("vs_delegation", "ok", "", extra)
            evaluator.assert_called_once()
