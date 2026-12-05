"""CPU tests for the Experiment 2 capacity table and scoring helpers.

    cd experiments/exp2_budget_sweep && python3 -m unittest discover -s tests
"""
import json
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
WORKSPACE = HERE.parents[1] / "main/workspace"
sys.path.insert(0, str(HERE))
import score_sweep  # noqa: E402
import sweep_capacity  # noqa: E402


class CapacityTable(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.table = json.loads((HERE / "capacity_table.json").read_text())
        cls.rp = sweep_capacity.load_runner(WORKSPACE)
        cls.predictor = sweep_capacity.Predictor(cls.rp, cls.rp.load_json(WORKSPACE / "ice/main_config.json"))

    def test_sources_match_workspace(self):
        sources = self.table["sources"]
        self.assertEqual(sources["run_pilot.py"], self.rp.file_sha256(WORKSPACE / "run_pilot.py"))
        self.assertEqual(sources["main_config.json"], self.rp.file_sha256(WORKSPACE / "ice/main_config.json"))

    def test_covers_every_cell(self):
        self.assertEqual(len(self.table["questions"]), 92)
        for q in self.table["questions"].values():
            self.assertEqual(set(q["levels"]), set(self.table["levels"]))
            for cell in q["levels"].values():
                self.assertEqual(set(cell["methods"]), set(sweep_capacity.METHODS))

    def test_16mib_settings_reproduced(self):
        target = 32 * 8 * 128
        self.assertEqual(self.predictor.best("pyramidkv", 5000, target)[0], 117)
        self.assertEqual(self.predictor.best("headkv", 5000, target)[0], 120)

    def test_predictions_recompute(self):
        for qid in list(self.table["questions"])[::23]:
            q = self.table["questions"][qid]
            for level in q["levels"].values():
                for method in ("pyramidkv", "headkv"):
                    cell = level["methods"][method]
                    rows = self.predictor.rows(method, q["input_token_count"], cell["capacity"])
                    self.assertEqual(rows, cell["predicted_rows"])

    def test_known_unmatched_counts(self):
        unmatched = lambda m, l: sum(not q["levels"][l]["methods"][m]["matched"] for q in self.table["questions"].values())
        self.assertEqual(unmatched("headkv", "50"), 92)
        self.assertEqual(unmatched("pyramidkv", "1"), 51)
        self.assertEqual(unmatched("snapkv", "1"), 0)


class Scoring(unittest.TestCase):
    def test_bootstrap_constant(self):
        ci = score_sweep.bootstrap([1.0] * 20, resamples=200)
        self.assertEqual((ci["low"], ci["high"], ci["mean"]), (1.0, 1.0, 1.0))

    def test_evidence_features(self):
        f = score_sweep.evidence_features("aa bb The Answer here. the answer", ["the answer"])
        self.assertEqual(f["occurrences"], 2)
        self.assertTrue(0 < f["relative_position"] < 1)

    def test_spearman(self):
        self.assertEqual(score_sweep.spearman([1, 2, 3, 4], [10, 20, 30, 40]), 1.0)


if __name__ == "__main__":
    unittest.main()
