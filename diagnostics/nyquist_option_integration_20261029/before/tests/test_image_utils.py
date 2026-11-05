import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from optics.image_utils import (
    load_target_intensity,
    mean_squared_error,
    prepare_intensity_for_display,
)


class LoadTargetIntensityTest(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.image_path = Path(self.temporary_directory.name) / "target.png"

        image = np.zeros((2, 2, 3), dtype=np.uint8)
        image[..., 0] = np.array([[0, 64], [128, 255]], dtype=np.uint8)
        Image.fromarray(image, mode="RGB").save(self.image_path)

    def tearDown(self):
        self.temporary_directory.cleanup()

    def test_loads_red_channel_as_float_tensor(self):
        intensity = load_target_intensity(
            self.image_path,
            size=2,
            channel="red",
            normalization=None,
        )

        self.assertEqual(intensity.shape, (2, 2))
        self.assertEqual(intensity.dtype, torch.float32)
        self.assertAlmostEqual(intensity[1, 1].item(), 1.0)

    def test_mean_and_max_normalization(self):
        mean_normalized = load_target_intensity(
            self.image_path, 2, normalization="mean"
        )
        max_normalized = load_target_intensity(
            self.image_path, 2, normalization="max"
        )

        self.assertAlmostEqual(mean_normalized.mean().item(), 1.0, places=6)
        self.assertAlmostEqual(max_normalized.max().item(), 1.0, places=6)


class MeanSquaredErrorTest(unittest.TestCase):
    def test_returns_expected_value_and_keeps_gradient(self):
        target = torch.tensor([0.0, 1.0])
        reconstruction = torch.tensor([1.0, 3.0], requires_grad=True)

        loss = mean_squared_error(target, reconstruction)
        loss.backward()

        self.assertAlmostEqual(loss.item(), 2.5)
        self.assertIsNotNone(reconstruction.grad)

    def test_rejects_different_shapes(self):
        with self.assertRaises(ValueError):
            mean_squared_error(torch.zeros(2, 2), torch.zeros(3, 3))


class PrepareIntensityForDisplayTest(unittest.TestCase):
    def test_max_mode_divides_by_maximum(self):
        image = np.array([[0.0, 2.0], [4.0, 8.0]])

        display = prepare_intensity_for_display(image, mode="max")

        np.testing.assert_allclose(
            display,
            np.array([[0.0, 0.25], [0.5, 1.0]]),
        )

    def test_clip_mode_does_not_rescale_values_below_one(self):
        image = torch.tensor([[-0.2, 0.4], [1.0, 3.0]])

        display = prepare_intensity_for_display(image, mode="clip")

        np.testing.assert_allclose(
            display,
            np.array([[0.0, 0.4], [1.0, 1.0]]),
        )

    def test_rejects_unknown_mode(self):
        with self.assertRaises(ValueError):
            prepare_intensity_for_display(np.ones((2, 2)), mode="unknown")


if __name__ == "__main__":
    unittest.main()
