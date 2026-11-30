import math
import tempfile
import unittest
from pathlib import Path

from optics.experiment_utils import get_output_directory, scheduled_learning_rate


class ScheduledLearningRateTest(unittest.TestCase):
    def test_fixed_rate_at_every_iteration(self):
        rates = [scheduled_learning_rate(i, 0.02, 5, use_schedule=False) for i in range(10)]
        self.assertEqual(rates, [0.02] * 10)

    def test_cosine_start_middle_end_and_after_decay(self):
        rates = [scheduled_learning_rate(i, 0.04, 5, use_schedule=True) for i in range(6)]
        self.assertEqual(rates[0], 0.04)
        self.assertAlmostEqual(rates[2], 0.02)
        self.assertEqual(rates[4:], [0.0, 0.0])

    def test_single_iteration_uses_initial_rate(self):
        for use_schedule in (False, True):
            self.assertEqual(scheduled_learning_rate(0, 0.03, 1, use_schedule=use_schedule), 0.03)

    def test_matches_previous_one_based_cosine(self):
        for initial_lr, horizon in ((0.05, 2000), (0.05, 8000), (0.05, 32000), (0.02, 37)):
            with self.subTest(initial_lr=initial_lr, horizon=horizon):
                previous = [
                    0.5 * initial_lr * (1 + math.cos(math.pi * (step - 1) / (horizon - 1)))
                    for step in range(1, horizon + 1)
                ]
                current = [
                    scheduled_learning_rate(i, initial_lr, horizon, use_schedule=True)
                    for i in range(horizon)
                ]
                self.assertEqual(current, previous)

    def test_early_stop_preserves_u_statistic_schedule(self):
        horizon = 8000
        updates = 2400
        last_rate = scheduled_learning_rate(updates - 1, 0.05, horizon, use_schedule=True)
        self.assertEqual(last_rate, 0.025 * (1 + math.cos(math.pi * 2399 / 7999)))
        self.assertAlmostEqual(last_rate, 0.0397, places=4)
        self.assertEqual(scheduled_learning_rate(horizon - 1, 0.05, horizon, use_schedule=True), 0.0)


class GetOutputDirectoryTest(unittest.TestCase):
    def test_creates_directory_named_after_script(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            project_root = Path(temporary_directory)

            output_directory = get_output_directory(
                project_root,
                "/somewhere/example_script.py",
            )

            self.assertEqual(
                output_directory,
                project_root / "outputs" / "example_script",
            )
            self.assertTrue(output_directory.is_dir())


if __name__ == "__main__":
    unittest.main()
