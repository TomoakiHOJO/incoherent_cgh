"""Two-plane patch optimization agrees with full-field CGH and saves both planes."""

import contextlib
import csv
import io
import itertools
import json
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import torch

from examples import inverseAandBwithtile_fixed_patch as fixed
from examples import inverseAandBwithtile_random_patch as experiment
from examples import inverseAandBwithtile_random_patch2 as partial
from optics.image_utils import mean_squared_error
from optics.phase_utils import make_initial_phase
from optics.shifted_asm import TiledShiftedAngularSpectrum
from optics.shifted_asm_patch import ShiftedASMPatchPropagator
from optics.tiled_shifted_asm_sequential import SequentialTiledShiftedAngularSpectrum


class TwoPlanePatchTest(unittest.TestCase):
    def test_independent_origins_use_each_planes_own_field_and_target_crop(self):
        # Grid-aligned patches must agree with independent crops from the
        # batched full-field propagators, including the summed gradient update.
        generator = torch.Generator().manual_seed(8)
        targets = {label: torch.rand(16, 16, generator=generator) for label in ("A", "B")}
        patches, full, controls = {}, {}, {}
        for label, distance in (("A", 0.0003), ("B", 0.0005)):
            options = dict(field_size=16, tile_size=8, wavelength=633e-9,
                           z=distance, pitch=10e-6, pad_factor=2)
            patches[label] = ShiftedASMPatchPropagator(patch_size=8, **options)
            full[label] = SequentialTiledShiftedAngularSpectrum(**options)
            controls[label] = TiledShiftedAngularSpectrum(**options)

        phase = torch.nn.Parameter(make_initial_phase(16, "cpu", "random", seed=17))
        log_amplitude = torch.nn.Parameter(torch.tensor(0.0))
        optimizer = torch.optim.Adam([phase, log_amplitude], lr=0.02)
        field = log_amplitude.exp() * torch.exp(1j * phase)
        loss_a = mean_squared_error(targets["A"][:8, :8],
                                    controls["A"](field).abs().square()[:8, :8])
        loss_b = mean_squared_error(targets["B"][8:, 8:],
                                    controls["B"](field).abs().square()[8:, 8:])
        (loss_a + loss_b).backward()
        optimizer.step()

        settings = dict(DEVICE="cpu", N=16, PATCH_SIZE=8, NUM_ITERS=1,
                        FULL_EVAL_INTERVAL=2, INITIAL_PHASE="random", SEED=17,
                        LR=0.02, USE_LEARNING_RATE_SCHEDULE=False,
                        SHARED_PATCH_ORIGIN=False)
        sampler = Mock(side_effect=[(0, 0), (8, 8)])
        with patch.multiple(experiment, **settings), contextlib.redirect_stdout(io.StringIO()):
            actual = experiment.optimize(targets, patches, full, patch_sampler=sampler)
        self.assertEqual(sampler.call_count, 2)
        torch.testing.assert_close(actual[0], phase)
        torch.testing.assert_close(actual[1], log_amplitude)
        self.assertAlmostEqual(actual[2][0]["patch_loss_A"], loss_a.item(), places=6)
        self.assertAlmostEqual(actual[2][0]["patch_loss_B"], loss_b.item(), places=6)

    def test_full_size_patch_matches_existing_two_plane_full_field_optimization(self):
        # A full-size patch removes sampling from the comparison. The control
        # follows inverseAandBsinpukuwithtile with its batched full propagator.
        settings = dict(DEVICE="cpu", N=16, PATCH_SIZE=16, NUM_ITERS=3,
                        FULL_EVAL_INTERVAL=2, INITIAL_PHASE="random", SEED=17,
                        LR=0.02, USE_LEARNING_RATE_SCHEDULE=False)
        generator = torch.Generator().manual_seed(8)
        targets = {label: torch.rand(16, 16, generator=generator) for label in ("A", "B")}
        patches, full, controls = {}, {}, {}
        for label, distance in (("A", 0.0003), ("B", 0.0005)):
            options = dict(field_size=16, tile_size=16, wavelength=633e-9,
                           z=distance, pitch=10e-6, pad_factor=2,
                           mask_type="soft", mask_delta_pixels=2,
                           nyquist_average=True)
            patches[label] = ShiftedASMPatchPropagator(patch_size=16, **options)
            full[label] = SequentialTiledShiftedAngularSpectrum(**options)
            controls[label] = TiledShiftedAngularSpectrum(**options)

        phase = torch.nn.Parameter(make_initial_phase(16, "cpu", "random", seed=17))
        log_amplitude = torch.nn.Parameter(torch.tensor(0.0))
        optimizer = torch.optim.Adam([phase, log_amplitude], lr=0.02)
        reference_losses = []
        for _ in range(3):
            optimizer.zero_grad()
            field = log_amplitude.exp() * torch.exp(1j * phase)
            loss_a = mean_squared_error(targets["A"], controls["A"](field).abs().square())
            loss_b = mean_squared_error(targets["B"], controls["B"](field).abs().square())
            loss = loss_a + loss_b
            loss.backward()
            optimizer.step()
            reference_losses.append(loss.item())

        with patch.multiple(experiment, **settings), contextlib.redirect_stdout(io.StringIO()):
            actual = experiment.optimize(targets, patches, full)
        torch.testing.assert_close(actual[0], phase)
        torch.testing.assert_close(actual[1], log_amplitude)
        np.testing.assert_allclose([row["patch_loss"] for row in actual[2]],
                                   reference_losses, rtol=1e-6)
        self.assertEqual([row["iteration"] for row in actual[3]], [-1, 1, 2])
        with torch.no_grad():
            field = log_amplitude.exp() * torch.exp(1j * phase)
            for label in ("A", "B"):
                expected = controls[label](field).abs().square()
                torch.testing.assert_close(actual[4][label], expected)
                torch.testing.assert_close(actual[5][label], mean_squared_error(targets[label], expected))
                self.assertFalse(actual[4][label].requires_grad)

    def test_all_three_entrypoints_save_both_planes_and_original_sampling(self):
        # Exercise the actual image loading, distinct z values, shared optimizer,
        # wrappers, full evaluations, and saved artifacts in an isolated folder.
        variants = ((experiment, experiment.select_random_patch),
                    (fixed, fixed.select_fixed_tile_patch),
                    (partial, partial.select_random_patch))
        for shared, (module, sampler) in itertools.product((True, False), variants):
            with self.subTest(module=module.__name__, shared=shared), tempfile.TemporaryDirectory() as folder:
                output = Path(folder)
                previous = {name: getattr(experiment, name) for name in
                            ("N", "PATCH_SIZE", "Z_A", "Z_B", "MASK_TYPE", "OUTPUT_DIR",
                             "SHARED_PATCH_ORIGIN")}
                settings = dict(DEVICE="cpu", N=32, TILE_SIZE=16, PATCH_SIZE=16,
                                NUM_ITERS=3, FULL_EVAL_INTERVAL=2, OUTPUT_DIR=output,
                                SHARED_PATCH_ORIGIN=shared)
                with patch.multiple(module, **settings), contextlib.redirect_stdout(io.StringIO()):
                    module.main()
                if module is not experiment:
                    for name, value in previous.items():
                        self.assertEqual(getattr(experiment, name), value)
                config = json.loads((output / "run_config.json").read_text())
                quality = json.loads((output / "quality_metrics.json").read_text())
                self.assertEqual(config["planes"]["A"]["distance_metres"], 0.03)
                self.assertEqual(config["planes"]["B"]["distance_metres"], 0.05)
                self.assertTrue(config["planes"]["A"]["target_image_path"].endswith("pepper.tiff"))
                self.assertTrue(config["planes"]["B"]["target_image_path"].endswith("mandrill.tiff"))
                self.assertEqual(config["shared_patch_origin_between_planes"], shared)
                self.assertEqual(config["mask_type"], module.MASK_TYPE)
                self.assertEqual(config["initial_phase"], module.INITIAL_PHASE)
                self.assertEqual(config["nyquist_average"], module.NYQUIST_AVERAGE)
                phase = np.load(output / "phase_hologram.npy")
                self.assertEqual(phase.shape, (32, 32))
                self.assertTrue(np.isfinite(phase).all())
                self.assertGreater(np.load(output / "optimized_amplitude.npy").item(), 0)
                for label in ("A", "B"):
                    reconstruction = np.load(output / f"reconstructed_{label}.npy")
                    self.assertEqual(reconstruction.shape, (32, 32))
                    self.assertTrue(np.isfinite(reconstruction).all())
                    self.assertGreaterEqual(reconstruction.min(), 0)
                    self.assertIn("ssim", quality["planes"][label]["metrics"])
                self.assertAlmostEqual(quality["final_full_field_mse"], sum(
                    quality["planes"][label]["final_full_field_mse"] for label in ("A", "B")))
                with (output / "patch_history.csv").open() as file:
                    rows = list(csv.DictReader(file))
                self.assertEqual(len(rows), 3)
                generator = random.Random(module.SEED)
                for row in rows:
                    expected_a = sampler(32, 16, generator)
                    expected_b = expected_a if shared else sampler(32, 16, generator)
                    self.assertEqual((int(row["patch_top"]), int(row["patch_left"])),
                                     expected_a)
                    self.assertEqual((int(row["patch_top_A"]), int(row["patch_left_A"])),
                                     expected_a)
                    self.assertEqual((int(row["patch_top_B"]), int(row["patch_left_B"])),
                                     expected_b)
                    self.assertAlmostEqual(float(row["patch_loss"]),
                                           float(row["patch_loss_A"]) + float(row["patch_loss_B"]), places=6)
                if not shared:
                    self.assertTrue(any(
                        (row["patch_top_A"], row["patch_left_A"]) !=
                        (row["patch_top_B"], row["patch_left_B"]) for row in rows))
                with (output / "full_evaluation_history.csv").open() as file:
                    full_rows = list(csv.DictReader(file))
                self.assertEqual([int(row["iteration"]) for row in full_rows], [-1, 1, 2])
                for name in ("inverse_result.png", "optimization_history.png", "phase_hologram_preview.png"):
                    self.assertGreater((output / name).stat().st_size, 0)
                if module is partial:
                    self.assertEqual(config["patch_loss_denominator"], 16**2)
                    self.assertFalse(config["outside_target_in_loss"])
                    self.assertTrue(any(int(row["patch_top"]) < 0 or int(row["patch_left"]) > 16 for row in rows))


if __name__ == "__main__":
    unittest.main()
