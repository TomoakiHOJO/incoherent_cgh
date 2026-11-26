import tempfile
import unittest
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")

from optics.phase_utils import save_phase_hologram, wrap_phase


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
