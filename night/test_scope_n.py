import unittest

from test_fork05 import fixture, script, FINAL


class PanelScope(unittest.TestCase):
    def test_explicit_panel_only(self):
        x = fixture()
        x.row.alias = "PF01"
        x.v.harness._manifest = lambda domain, target: {"P": [x.row.key, "b", "c", "d"]}
        with self.assertRaises(ValueError):
            script(x, FINAL)
        script(x, FINAL, train_r_panel=True)
        for field, value in (
            ("alias", "PF02"),
            ("alias", "PF05"),
            ("alias", "PD01"),
            ("split", "T"),
            ("domain", "other"),
        ):
            old = getattr(x.row, field)
            setattr(x.row, field, value)
            with self.assertRaises(ValueError):
                script(x, FINAL, train_r_panel=True)
            setattr(x.row, field, old)

    def test_runtime_subset(self):
        import study_n
        import sources_g02
        import trial_n

        _, v, rows, jobs = study_n.inventory("screen")
        self.assertEqual(set(rows), trial_n.PANEL)
        self.assertEqual(len(jobs), 192)
        names = sources_g02.needed(v, rows, runtime=True)
        for kind in ("public", "private", "security"):
            self.assertEqual(
                {k for k in names if "/" + kind + "/" in k},
                {f"sources/{r.domain}/{kind}/{r.key}.json" for r in rows.values()},
            )
        self.assertEqual(sum(r.c7 for r in rows.values()), 1)
        self.assertEqual(sum(r.counter for r in rows.values()), 1)
