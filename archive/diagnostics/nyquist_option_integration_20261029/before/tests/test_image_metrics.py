import json
import math
import unittest

import numpy as np
import torch

from optics.image_metrics import compute_image_metrics, json_safe_number


class ComputeImageMetricsTest(unittest.TestCase):
    def setUp(self):
        axis = np.linspace(0.0, 1.0, 32, dtype=np.float64)
        self.target = np.outer(axis, axis)

    def test_identical_images(self):
        metrics = compute_image_metrics(self.target, self.target)

        self.assertEqual(metrics["mse"], 0.0)
        self.assertTrue(math.isinf(metrics["psnr"]))
        self.assertAlmostEqual(metrics["ssim"], 1.0, places=12)

    def test_more_noise_lowers_psnr(self):
        rng = np.random.default_rng(1234)
        noise = rng.normal(size=self.target.shape)

        mild = compute_image_metrics(self.target, self.target + 0.01 * noise)
        strong = compute_image_metrics(self.target, self.target + 0.10 * noise)

        self.assertGreater(mild["psnr"], strong["psnr"])

    def test_shape_mismatch_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "same shape"):
            compute_image_metrics(self.target, np.zeros((32, 31)))

    def test_ssim_is_computed(self):
        reconstructed = self.target.copy()
        reconstructed[12:20, 12:20] += 0.2

        metrics = compute_image_metrics(self.target, reconstructed)

        self.assertTrue(math.isfinite(metrics["ssim"]))
        self.assertLess(metrics["ssim"], 1.0)

    def test_torch_and_numpy_inputs_match(self):
        reconstructed = self.target + 0.02
        numpy_metrics = compute_image_metrics(self.target, reconstructed)
        torch_metrics = compute_image_metrics(
            torch.from_numpy(self.target),
            torch.from_numpy(reconstructed),
        )

        for name in ("mse", "psnr", "ssim"):
            self.assertAlmostEqual(
                numpy_metrics[name], torch_metrics[name], places=12
            )

    def test_values_above_one_are_not_clipped_or_normalized(self):
        target = np.zeros((32, 32), dtype=np.float64)
        reconstructed = np.full((32, 32), 2.0, dtype=np.float64)

        metrics = compute_image_metrics(target, reconstructed)

        self.assertEqual(metrics["mse"], 4.0)
        self.assertAlmostEqual(
            metrics["psnr"], 10.0 * math.log10(1.0 / 4.0), places=12
        )

    def test_nonfinite_values_are_rejected(self):
        reconstructed = self.target.copy()
        reconstructed[0, 0] = np.nan

        with self.assertRaisesRegex(ValueError, "NaN or Inf"):
            compute_image_metrics(self.target, reconstructed)

    def test_infinite_psnr_has_a_standard_json_representation(self):
        metrics = compute_image_metrics(self.target, self.target)
        payload = {"psnr": json_safe_number(metrics["psnr"])}

        encoded = json.dumps(payload, allow_nan=False)

        self.assertEqual(json.loads(encoded)["psnr"], "Infinity")


if __name__ == "__main__":
    unittest.main()
