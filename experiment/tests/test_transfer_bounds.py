"""Transfer bounds on tied minimizers and the two sharp examples in Appendix B."""

import unittest

import pandas as pd

from experiment.algorithms.decision_rules import freeze_menus
from experiment.algorithms.segment_regret import solve_segment
from experiment.reports.transfer_bounds import audit_panel, summarize


def singleton_table(values):
    table = [0.] * (1 << len(values))
    for i, value in enumerate(values):
        table[1 << i] = value
    return table


def plan_for(a, b, n, nominees):
    result = solve_segment(a, b, n=n, r=2)
    return {
        "upstream": {
            "chosen": {"segment": result["selected"]},
            "menus": freeze_menus(a, b, n=n, r=2),
            "risks": {str(d): v for d, v in result["risks"].items()},
        },
        "nomination_r2": {"nominees": {"all": nominees}},
    }


class TransferTests(unittest.TestCase):
    def test_zero_perturbation_and_ties(self):
        a, b = [0.2] * 16, [0.8] * 16
        plan = plan_for(a, b, 4, [0, 1, 2, 3])
        panel, pairs, groups = audit_panel(a, b, a, b, plan, 4)
        self.assertEqual(len(pairs), 6)
        self.assertEqual(len(groups), 4)
        self.assertEqual(panel["segment_ties"], 6)
        self.assertEqual(panel["all_ties"], 4)
        self.assertEqual(panel["delta"], 0)
        self.assertEqual(panel["omega"], 0)
        report = summarize(pd.DataFrame([dict(family="test", **panel)]))
        self.assertTrue(report["median_ratio"].isna().all())
        self.assertTrue((report["zero_bound"] == 1).all())
        self.assertTrue((report["violations"] == 0).all())

    def test_wrong_minimizer_set_is_rejected(self):
        a = [0.5] * 16
        plan = plan_for(a, a, 4, [0])
        with self.assertRaisesRegex(ValueError, "minimizers"):
            audit_panel(a, a, a, a, plan, 4)

    def test_deletion_attains_four_w_delta(self):
        a, b = singleton_table([.75, .25, 0]), singleton_table([.25, .75, 0])
        d = .05
        ta = singleton_table([.75 + d, .25 - d, 0])
        tb = singleton_table([.25 + d, .75 - d, 0])
        plan = plan_for(a, b, 3, [2])
        panel, _, _ = audit_panel(a, b, ta, tb, plan, 3)
        bound = 4 * (2 / 3 + .1) * d
        self.assertEqual(panel["segment_ties"], 2)
        self.assertAlmostEqual(panel["deletion_bound"], bound)
        self.assertAlmostEqual(panel["worst_tied_deletion_excess"], bound)
        self.assertAlmostEqual(panel["deletion_excess"], bound / 2)
        self.assertAlmostEqual(panel["max_abs_error"], bound / 2)

    def test_nomination_attains_eight_w_delta(self):
        a = singleton_table([.9, .2, .8, .6])
        b = singleton_table([.2, .9, .6, .8])
        ta = singleton_table([.905, .195, .795, .595])
        tb = singleton_table([.205, .895, .605, .805])
        plan = plan_for(a, b, 4, [0, 1, 2, 3])
        panel, _, groups = audit_panel(a, b, ta, tb, plan, 4)
        w = 3 / 4 + .1
        for row, cost in zip(groups, [.22, .18, .20, .20], strict=True):
            self.assertAlmostEqual(row["C_Ru"], .20 * w)
            self.assertAlmostEqual(row["C_L"], cost * w)
        self.assertAlmostEqual(panel["nomination_bound"], 8 * w / 200)
        self.assertAlmostEqual(panel["worst_tied_nomination_excess"], 8 * w / 200)
        self.assertAlmostEqual(panel["nomination_excess"], 4 * w / 200)
        self.assertAlmostEqual(panel["max_cost_error"], panel["omega"])


if __name__ == "__main__":
    unittest.main()
