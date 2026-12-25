"""Exercise the screen queue, scalar protocol, seal and reports without GPUs."""

import tempfile
import unittest
from pathlib import Path

from tests.test_analysis import observation
from tests.test_panel import arm
from vs import audit, plan, report, runtime, screen
from vs.dispatch import Queue


class ScreenPipeline(unittest.TestCase):
    def test_real_queue_synthetic_workers(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            q = Queue(root)
            q.limit(gpus_per_job=8, actor_gpus=4, max_workers=2)
            data = root / "sources"
            keys = ["a", "b", "c", "d"]
            for d in plan.DOMAINS:
                directory = data / d
                directory.mkdir(parents=True)
                runtime.put(directory / "manifest.json", dict(V=keys))
                runtime.put(
                    directory / "inventory.json",
                    dict(tasks={k: dict(family=k, has_y=True) for k in keys}),
                )
            config = dict(scope="screen", screen_seed=11, final=False, data=str(data))
            real = runtime.Handler(q, config)

            def tick():
                plan.expand(
                    q,
                    scope="screen",
                    screen_seed=11,
                    screen_arms=screen.ARMS,
                    p_budget=1024,
                )

            def handle(name, p, w):
                t = p["kind"]
                if t in ("preflight", "probe"):
                    return dict(passed=True, reached=8)
                if t == "survey":
                    runtime.put(
                        w / "sample.json", dict(reachable=keys, all_families=keys)
                    )
                    return dict(ready=True)
                if t == "train":
                    if p.get("pilot"):
                        runtime.put(
                            w / "families.json", [keys] * (p["end"] - p["start"])
                        )
                    return dict(effective=p["end"], digest={"policy": name})
                if t == "pilot_panel":
                    runtime.put(
                        w / "sample.json",
                        dict(
                            actual=arm(),
                            noise=dict(noise=0.001),
                            static={"AA": dict(old=arm(), new=arm(), shuffle=arm())},
                        ),
                    )
                    return {}
                if t == "pilot_fork":
                    runtime.put(w / "sample.json", {"4": arm()})
                    return {}
                if t == "search":
                    return dict(candidate="unique" + name)
                if t == "branch":
                    runtime.put(
                        w / "sample.json",
                        dict(old=arm(), new=arm()) if p["side"] == "static" else arm(),
                    )
                    return {}
                if t == "eval":
                    self.assertEqual(p["split"], "V")
                    self.assertEqual(q.status()["seal"], "done")
                    runtime.put(
                        w / "observations.json",
                        {k: [observation(0.7)] * p["n"] for k in keys},
                    )
                    return {}
                if t == "explain":
                    return {}
                return real(name, p, w)

            q.run(handle, tick=tick, exit_when_complete=True)
            self.assertTrue(
                all(v == "done" for v in q.status().values()),
                {k: v for k, v in q.status().items() if v != "done"},
            )
            self.assertIn("release", q.status())
            for d in plan.DOMAINS:
                self.assertEqual(q.result(d + ".Open.11.complete")["attempts"], 3)
                for other in ("R", "Enhanced", "Static"):
                    row = q.result("compare.V." + d + "." + other + ".Open")
                    self.assertEqual((row["uncertain"], row["support"]), (1, 0))
            report.publish(q, "a" * 12)
            audit._snapshot(root)
