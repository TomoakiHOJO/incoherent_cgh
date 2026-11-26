import tempfile
import unittest
from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")

from optics.phase_utils import make_initial_phase, save_phase_hologram, wrap_phase


class InitialPhaseTest(unittest.TestCase):
    def test_zero_phase_has_requested_shape_dtype_and_device(self):
        phase = make_initial_phase(16, torch.device("cpu"), "zero")

        self.assertEqual(phase.shape, (16, 16))
        self.assertEqual(phase.dtype, torch.float32)
        self.assertEqual(phase.device, torch.device("cpu"))
        self.assertEqual(torch.count_nonzero(phase).item(), 0)

    def test_random_seed_is_reproducible_and_changes_initial_phase(self):
        phase = make_initial_phase(16, "cpu", "random", seed=42)
        repeated = make_initial_phase(16, "cpu", "random", seed=42)
        other = make_initial_phase(16, "cpu", "random", seed=43)

        self.assertTrue(torch.equal(phase, repeated))
        self.assertFalse(torch.equal(phase, other))
        self.assertTrue(torch.all((phase >= 0) & (phase < 2 * torch.pi)))

    def test_matches_previous_patch_initialization_without_global_rng_changes(self):
        generator = torch.Generator(device="cpu").manual_seed(123)
        expected = 2 * torch.pi * torch.rand(
            (16, 16), generator=generator, dtype=torch.float32, device="cpu"
        )
        before = torch.random.get_rng_state().clone()

        actual = make_initial_phase(16, "cpu", "random", seed=123)

        self.assertTrue(torch.equal(actual, expected))
        self.assertTrue(torch.equal(torch.random.get_rng_state(), before))

    def test_rejects_unknown_mode_and_invalid_size(self):
        with self.assertRaises(ValueError):
            make_initial_phase(16, "cpu", "unknown")
        for size in (0, -1, 1.5, True):
            with self.subTest(size=size), self.assertRaises(ValueError):
                make_initial_phase(size, "cpu", "zero")


class WrapPhaseTest(unittest.TestCase):
    def test_wraps_phase_to_zero_through_two_pi(self):
        phase = np.array([[-np.pi, 0.0], [2 * np.pi, 3 * np.pi]])

        wrapped = wrap_phase(phase)

        np.testing.assert_allclose(
            wrapped,
            np.array([[np.pi, 0.0], [0.0, np.pi]]),
            atol=1e-12,
        )
        self.assertTrue(np.all(wrapped >= 0.0))
        self.assertTrue(np.all(wrapped < 2 * np.pi))

    def test_save_writes_wrapped_array_and_preview(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_directory = Path(temporary_directory)
            npy_path = output_directory / "phase.npy"
            preview_path = output_directory / "phase.png"

            saved = save_phase_hologram(
                np.array([[-np.pi, 0.0], [2 * np.pi, 3 * np.pi]]),
                npy_path,
                preview_path,
            )

            np.testing.assert_allclose(np.load(npy_path), saved)
            self.assertTrue(np.all(saved >= 0.0))
            self.assertTrue(np.all(saved < 2 * np.pi))
            self.assertTrue(preview_path.is_file())


if __name__ == "__main__":
    unittest.main()
