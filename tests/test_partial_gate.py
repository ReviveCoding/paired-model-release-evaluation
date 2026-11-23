from itertools import product
import unittest

import numpy as np

from gate import Gate, UNKNOWN


class PartialGate(unittest.TestCase):
    def test_bounds_and_verdict_against_all_completions(self):
        suites = {
            "BFCL": ["miss_func", "base", "miss_param", "long_context", "base"],
            "IFEval": ["multiple", "single", "multiple", "single", "single"],
        }
        for suite, groups in suites.items():
            for floor, loss, retention in [(20, 20, True), (0, 50, True), (40, 20, False)]:
                gate = Gate(suite, groups, floor=floor, loss=loss, retention=retention)
                for states in product(range(3), repeat=4):
                    old = np.array([states[0], 1, states[1], 0, 1])
                    new = np.array([states[2], 0, states[3], 1, 1])
                    old_fill = self.completions(old)
                    new_fill = self.completions(new)
                    margins = []
                    for r, y in product(old_fill, new_fill):
                        old_passes, new_passes = gate.scope @ r, gate.scope @ y
                        sizes = gate.scope.sum(axis=1)
                        rows = list(sizes + 20 * (new_passes - old_passes))
                        if floor:
                            rows.extend(100 * new_passes - floor * sizes)
                        if retention:
                            prior = r[gate.crit]
                            lost = prior @ (1 - y[gate.crit])
                            rows.append(loss * prior.sum() - 100 * lost)
                        margins.append(rows)
                    margins = np.asarray(margins)
                    passes = (margins >= 0).all(axis=1)
                    expected = 1 if passes.all() else -1 if passes.any() else 0
                    with self.subTest(suite=suite, floor=floor, states=states):
                        verdict, _, lower, upper = gate.decide(old, new)
                        np.testing.assert_array_equal(lower, margins.min(axis=0))
                        np.testing.assert_array_equal(upper, margins.max(axis=0))
                        self.assertEqual(verdict, expected)

    @staticmethod
    def completions(scores):
        unknown = scores == UNKNOWN
        for values in product((0, 1), repeat=int(unknown.sum())):
            complete = scores.copy()
            complete[unknown] = values
            yield complete
