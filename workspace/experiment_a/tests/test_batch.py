import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location('batch', Path(__file__).resolve().parents[1] / 'run_batch.py')
batch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(batch)


class RepetitionDecisionTests(unittest.TestCase):
    rule = {'probe_repetitions': 3, 'r_if_p90_cv_le_0_05': 5, 'r_otherwise': 10, 'clock': 'host_generation_ms'}

    def test_stable_and_noisy_conditions(self):
        self.assertEqual(batch.choose_repetitions({'m/x': [100, 101, 99]}, self.rule)['repetitions'], 5)
        self.assertEqual(batch.choose_repetitions({'m/x': [100, 140, 70]}, self.rule)['repetitions'], 10)

    def test_missing_and_invalid_probes_cannot_fix_r(self):
        for series in ({}, {'m/x': [100, 100]}, {'m/x': [100, float('nan'), 100]}, {'m/x': [0, 0, 0]}):
            with self.assertRaises(ValueError):
                batch.choose_repetitions(series, self.rule)


if __name__ == '__main__':
    unittest.main()
