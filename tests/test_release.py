import csv
import json
import unittest

from reproduce import DATA, audit, example, inputs, load


class ReleaseEvidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panels = {p["change"]: p for p in load("paired_scores.json.gz")}

    def test_gpt52_retention_regression(self):
        report = example(self.panels)
        self.assertEqual(report["overall_passes"], [67, 94])
        self.assertEqual(report["critical_passes"], [30, 42])
        self.assertEqual(report["critical_old_passes_lost"], 7)
        self.assertEqual(report["release"], "REJECT")

    def test_archived_traces_against_census(self):
        result = audit(self.panels, load("policy_traces.json.gz"))
        self.assertEqual((result["releases"], result["replays"], result["early"], result["batch_commits"]),
                         (33, 1254, 1242, 31262))
        self.assertEqual(result["resource32_slots"]["matched_rollout16"], 3916)
        self.assertEqual(result["resource32_slots"]["witness_paired"], 4212)

    def test_higher_overall_with_failed_contract(self):
        improved = rejected = 0
        for panel in self.panels.values():
            gate, (old, new) = inputs(panel, range(len(panel["items"])))
            if new.sum() > old.sum():
                improved += 1
                rejected += int(not gate.census(old, new))
        self.assertEqual((improved, rejected), (20, 15))

    def test_measured_gpu_comparisons(self):
        policies = json.loads((DATA/"reduced_bf16_totals.json").read_text())["policies"]
        saving = 1 - policies["combined"]["seconds"] / policies["uniform"]["seconds"]
        self.assertAlmostEqual(100 * saving, 42.04, places=2)
        with (DATA/"standardized_bf16_totals.csv").open(newline="") as file:
            direct = {r["method"]: r for r in csv.DictReader(file) if r["experiment"] != "policy"}
        self.assertEqual(int(direct["floor"]["charged"]), int(direct["learned"]["charged"]))
        self.assertAlmostEqual(float(direct["floor"]["elapsed_s"]) - float(direct["learned"]["elapsed_s"]), 0.80, places=2)
