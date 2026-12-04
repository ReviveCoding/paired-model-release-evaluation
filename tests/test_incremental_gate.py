import unittest

import numpy as np

from gate import Gate, UNKNOWN


class IncrementalGate(unittest.TestCase):
    def test_cached_rows_shared_bins_and_short_final_batch(self):
        for suite, groups in [("BFCL", ["base", "miss_func", "miss_param", "long_context"]),
                              ("IFEval", ["multiple", "single"])]:
            metadata = (groups * 5)[:-1]
            gate = Gate(suite, metadata)
            truth = np.random.default_rng(33).integers(0, 2, size=(2, len(metadata)))
            observed = np.full_like(truth, UNKNOWN)
            observed[0, ::3] = truth[0, ::3]
            counts = gate.score_counts(*observed)

            def compare():
                np.testing.assert_array_equal(counts, gate.score_counts(*observed))
                self.assertTrue(np.all(counts >= 0))
                self.assertEqual(counts.sum(), len(metadata))
                for joint in (True, False):
                    choice, reason, lo, hi = gate.decide_counts(counts, joint)
                    reference = gate.decide(*observed, use_joint=joint)
                    self.assertEqual((choice, reason), reference[:2])
                    np.testing.assert_array_equal(lo, reference[2])
                    np.testing.assert_array_equal(hi, reference[3])
            compare()
            for start in range(0, len(metadata), 5):
                span = slice(start, start + 5)
                for arm in (0, 1):
                    n = np.count_nonzero(observed[arm, span] == UNKNOWN)
                    self.assertEqual(gate.observe(counts, observed, arm, span, truth[arm, span]), n)
                    compare()
