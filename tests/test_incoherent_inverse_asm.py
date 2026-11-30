"""2段伝播の数値勾配、インコヒーレント平均、振幅射影を検証する。"""

import contextlib
import csv
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")

from example_inc import inverse_asm, inverse_sampled_shifted_asm
from optics.incoherent import (
    IncoherentTwoHologram,
    evaluate,
    projected_step,
    random_wavefronts,
)
from optics.image_utils import mean_squared_error


class IncoherentInverseASMTest(unittest.TestCase):
    def test_cli_learning_rates_are_applied_to_both_adam_groups(self):
        cases = (
            ([], "fixed", [(0.04, 0.02)] * 3),
            (["--lr-schedule", "cosine"], "cosine", [(0.04, 0.02), (0.02, 0.01), (0.0, 0.0)]),
        )
        for flags, schedule, expected in cases:
            with self.subTest(schedule=schedule), tempfile.TemporaryDirectory() as output:
                args = inverse_asm.parse_args([
                    "--device", "cpu", "--size", "12", "--steps", "3",
                    "--train-wavefronts", "2", "--eval-wavefronts", "2",
                    "--lr-amplitude", "0.04", "--lr-phase", "0.02",
                    "--output-dir", output, *flags,
                ])
                rates = []

                def record_step(optimizer, amplitude, phase, *, amplitude_max):
                    rates.append(tuple(group["lr"] for group in optimizer.param_groups))
                    projected_step(optimizer, amplitude, phase, amplitude_max=amplitude_max)

                with patch("optics.incoherent_experiment.projected_step", side_effect=record_step):
                    with contextlib.redirect_stdout(io.StringIO()):
                        inverse_asm.run(args)

                self.assertEqual(rates, expected)
                config = json.loads((Path(output) / "run_config.json").read_text())
                self.assertEqual(config["lr_schedule"], schedule)
                self.assertEqual((config["lr_amplitude"], config["lr_phase"]), expected[0])

    def test_measured_partial_patch_runs_preserve_updates_and_use_reference_asm(self):
        with tempfile.TemporaryDirectory() as output:
            root = Path(output)
            common = [
                "--size", "16", "--tile-size", "8", "--steps", "3",
                "--train-wavefronts", "2", "--eval-wavefronts", "3",
                "--eval-batch-size", "2", "--full-eval-interval", "1",
                "--method-zh", "shifted", "--gradient-mode", "speed", "--device", "cpu",
                "--mask-delta-pixels", "2",
            ]
            baseline = root / "baseline"
            measured = root / "measured"
            with contextlib.redirect_stdout(io.StringIO()):
                standard = inverse_sampled_shifted_asm.main([*common, "--output-dir", str(baseline)])
                timed = inverse_sampled_shifted_asm.main([
                    *common, "--output-dir", str(measured), "--measure-training",
                ])

            for name in ("amplitude_hologram.npy", "phase_hologram.npy"):
                np.testing.assert_array_equal(np.load(baseline / name), np.load(measured / name))
            expected = standard["screens"]["Z1"]["full_asm_evaluation"]["metrics_vs_target"]
            np.testing.assert_array_equal(
                np.load(baseline / "full_asm_reconstructed.npy"), np.load(measured / "reconstructed.npy"),
            )
            self.assertEqual(timed["training_measurement"]["stop_reason"], "updates")
            self.assertEqual(timed["training_measurement"]["mse_Z1"], expected["mse"])
            self.assertEqual(timed["training_measurement"]["ssim_Z1"], expected["ssim"])
            with (measured / "evaluation_history.csv").open(newline="") as stream:
                evaluations = list(csv.DictReader(stream))
            self.assertEqual([int(row["step"]) for row in evaluations], [0, 1, 2, 3])
            elapsed = [float(row["cumulative_training_seconds"]) for row in evaluations]
            self.assertEqual(elapsed[0], 0.0)
            self.assertTrue(all(before < after for before, after in zip(elapsed, elapsed[1:])))
            with (measured / "loss_history.csv").open(newline="") as stream:
                for row in csv.DictReader(stream):
                    top, left = (int(row[key]) for key in ("patch_top_Z1", "patch_left_Z1"))
                    expected_pixels = sum(
                        0 <= y < 16 and 0 <= x < 16
                        for y in range(top, top + 8) for x in range(left, left + 8)
                    )
                    self.assertEqual(int(row["observed_pixels_Z1"]), expected_pixels)

    def test_opposite_wavefronts_do_not_cancel_intensities(self):
        # w と -w は複素振幅平均なら0になるが、強度平均は a^2。
        model = IncoherentTwoHologram(8, 633e-9, 10e-6, 0, 0)
        amplitude = torch.linspace(0, 4, 64).reshape(8, 8)
        phase = torch.linspace(0, 2 * torch.pi, 64).reshape(8, 8)
        waves = torch.stack((torch.ones(8, 8), -torch.ones(8, 8))).to(torch.complex64)
        torch.testing.assert_close(model(amplitude, phase, waves), amplitude.square())

    def test_two_planes_match_dense_linear_operators_and_finite_differences(self):
        # 小格子の伝播を明示的な行列にして、図の行列積と照合する。
        size = 6
        model = IncoherentTwoHologram(size, 633e-9, 10e-6, 0.0003, 0.0005)
        basis = torch.eye(size * size, dtype=torch.complex128).reshape(-1, size, size)
        ph = model.ph(basis).reshape(size * size, -1).T
        p1 = model.screens['Z1'].full(basis).reshape(size * size, -1).T
        generator = torch.Generator().manual_seed(17)
        amplitude = (0.5 + torch.rand(size, size, generator=generator, dtype=torch.float64)).requires_grad_()
        phase = torch.rand(size, size, generator=generator, dtype=torch.float64).requires_grad_()
        waves = random_wavefronts(3, size, generator, "cpu").to(torch.complex128)
        target = torch.rand(size, size, generator=generator, dtype=torch.float64)
        fields = p1 @ torch.diag(phase.flatten().mul(1j).exp()) @ ph @ torch.diag(amplitude.flatten().to(torch.complex128)) @ waves.flatten(1).T
        expected = fields.abs().square().mean(dim=1).reshape(size, size)
        actual = model(amplitude, phase, waves)
        torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
        # 「波面ごとの損失の平均」になっていないことも確認する。
        per_wave_loss = (fields.abs().square() - target.flatten()[:, None]).square().mean()
        loss = mean_squared_error(target, actual)
        self.assertGreater((per_wave_loss - loss).item(), 1e-4)
        loss.backward()
        epsilon = 1e-5
        for parameter in (amplitude, phase):
            self.assertTrue(torch.isfinite(parameter.grad).all())
            self.assertGreater(parameter.grad.abs().max().item(), 1e-5)
            for row, column in ((0, 0), (2, 3), (5, 5)):
                with torch.no_grad():
                    original = parameter[row, column].item()
                    parameter[row, column] = original + epsilon
                    plus = mean_squared_error(target, model(amplitude, phase, waves)).item()
                    parameter[row, column] = original - epsilon
                    minus = mean_squared_error(target, model(amplitude, phase, waves)).item()
                    parameter[row, column] = original
                numeric = (plus - minus) / (2 * epsilon)
                self.assertAlmostEqual(parameter.grad[row, column].item(), numeric, places=7)

    def test_projection_clips_both_bounds_and_can_leave_a_bound(self):
        amplitude = torch.nn.Parameter(torch.tensor([[0.1, 3.9], [1.0, 2.0]]))
        phase = torch.nn.Parameter(torch.tensor([[-0.1, 7.0], [1.0, 2.0]]))
        optimizer = torch.optim.SGD([amplitude, phase], lr=1.0)
        amplitude.grad = torch.tensor([[1.0, -1.0], [0.2, -0.3]])
        phase.grad = torch.zeros_like(phase)
        projected_step(optimizer, amplitude, phase)
        torch.testing.assert_close(amplitude, torch.tensor([[0.0, 4.0], [0.8, 2.3]]))
        self.assertTrue(torch.all((phase >= 0) & (phase < 2 * torch.pi)))
        amplitude.grad = torch.tensor([[-0.5, 0.5], [0.0, 0.0]])
        projected_step(optimizer, amplitude, phase)
        torch.testing.assert_close(amplitude[:1], torch.tensor([[0.5, 3.5]]))

    def test_evaluation_chunks_match_full_average_with_remainder(self):
        size = 8
        model = IncoherentTwoHologram(size, 633e-9, 10e-6, 0.0003, 0.0005)
        amplitude = torch.linspace(0.2, 2, size * size).reshape(size, size)
        phase = torch.linspace(0, 3, size * size).reshape(size, size)
        before = torch.random.get_rng_state().clone()
        chunked = evaluate(model, amplitude, phase, count=7, batch_size=3, seed=99)
        full = evaluate(model, amplitude, phase, count=7, batch_size=7, seed=99)
        torch.testing.assert_close(chunked, full)
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        self.assertFalse(torch.equal(full, evaluate(model, amplitude, phase, 7, 7, seed=100)))


if __name__ == "__main__":
    unittest.main()
