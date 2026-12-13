import unittest

import numpy as np

from gate import CATEGORIES, Gate


class GroupContract(unittest.TestCase):
    def test_invalid_groups_cannot_drop_regressions(self):
        for unknown in ("miss_parm", None, np.nan, "", "multiple"):
            with self.subTest(group=unknown), self.assertRaises(ValueError):
                Gate("BFCL", [*CATEGORIES, unknown, unknown])
        gate = Gate("BFCL", [*CATEGORIES, "miss_param", "miss_param"])
        old = np.ones(6, dtype=int)
        new = np.array([1, 1, 1, 1, 0, 0])
        self.assertEqual(gate.census(old, new), 0)
        self.assertEqual(gate.decide(old, new)[0], 0)

    def test_only_named_suites_and_one_group_per_item(self):
        for suite, groups in (
            ("unknown", ["multiple", "single"]),
            ("IFEval", ["multiple", None]),
            ("IFEval", ["multiple", "base"]),
            ("BFCL", [CATEGORIES, CATEGORIES]),
        ):
            with self.subTest(suite=suite), self.assertRaises(ValueError):
                Gate(suite, groups)
