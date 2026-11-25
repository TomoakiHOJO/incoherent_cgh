"""手法③の分割勾配が強度平均MSEと一致し、保存物を②で再生できる。"""

import contextlib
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

from example_inc import inverse_shifted_asm as experiment
from example_inc import tiled_shifted_asm as forward
from optics.image_utils import load_target_intensity, mean_squared_error
from optics.incoherent import IncoherentTiledTwoHologram, evaluate, make_incoherent_model, incoherent_mse_backward, projected_step, random_wavefronts
from optics.phase_utils import make_initial_phase


class IncoherentShiftedInverseTest(unittest.TestCase):
    def test_two_pass_gradients_match_full_wavebank_for_all_batch_sizes(self):
        model = IncoherentTiledTwoHologram(4, 2, 633e-9, 10e-6, 0.0001, 0.0002,
                                          mask_delta_pixels=0.5)
        generator = torch.Generator().manual_seed(13)
        amplitude = (0.5 + torch.rand(4, 4, dtype=torch.float64, generator=generator)).requires_grad_()
        phase = torch.rand(4, 4, dtype=torch.float64, generator=generator).requires_grad_()
        target = torch.rand(4, 4, dtype=torch.float64, generator=generator)
        waves = random_wavefronts(5, 4, generator, "cpu").to(torch.complex128)
        expected_intensity = model(amplitude, phase, waves)
        expected_loss = mean_squared_error(target, expected_intensity)
        expected_gradients = torch.autograd.grad(expected_loss, (amplitude, phase))
        for batch_size in (1, 2, 5, 9):
            amplitude.grad = phase.grad = None
            calls = []

            def record(module, inputs):
                calls.append((torch.is_grad_enabled(), inputs[2].shape[0]))

            handle = model.register_forward_pre_hook(record)
            try:
                loss, intensity = incoherent_mse_backward(model, amplitude, phase, target, waves, batch_size)
            finally:
                handle.remove()
            torch.testing.assert_close(loss, expected_loss, rtol=1e-12, atol=1e-12)
            torch.testing.assert_close(intensity, expected_intensity, rtol=1e-12, atol=1e-12)
            for actual, expected in zip((amplitude.grad, phase.grad), expected_gradients):
                torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-12)
            self.assertFalse(loss.requires_grad or intensity.requires_grad)
            self.assertTrue(any(enabled for enabled, count in calls))
            self.assertTrue(any(not enabled for enabled, count in calls))
            self.assertTrue(all(count <= batch_size for enabled, count in calls))

    def test_training_matches_full_batch_adam_and_method2_replays_saved_pair(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            # Exact saved-array replay below compares one backend, not CPU/CUDA rounding.
            args = experiment.parse_args([
                "--size", "16", "--tile-size", "8", "--steps", "3", "--train-wavefronts", "5",
                "--train-batch-size", "2", "--eval-wavefronts", "5", "--eval-batch-size", "2",
                "--mask-delta-pixels", "1", "--zh", "0.0001", "--z1", "0.0002", "--seed", "17",
                "--reference-pad-factor", "3", "--device", "cpu",
            ])
            # 独立な通常の全波面autograd + Adamで3回更新したものを対照にする。
            model = IncoherentTiledTwoHologram(16, 8, args.wavelength, args.pitch, args.zh, args.z1,
                                              mask_delta_pixels=1)
            target = load_target_intensity(args.target, 16, channel=args.channel, normalization="max")
            amplitude = torch.nn.Parameter(torch.ones(16, 16))
            phase = torch.nn.Parameter(make_initial_phase(16, seed=17))
            optimizer = torch.optim.Adam([amplitude, phase], lr=0.05)
            generator = torch.Generator().manual_seed(18)
            for _ in range(3):
                optimizer.zero_grad(set_to_none=True)
                waves = random_wavefronts(5, 16, generator, "cpu")
                mean_squared_error(target, model(amplitude, phase, waves)).backward()
                projected_step(optimizer, amplitude, phase)
            with patch.object(experiment, "PROJECT_ROOT", root), contextlib.redirect_stdout(io.StringIO()):
                experiment.run(args)
            output = root / "outputs_inc/inverse_shifted_asm"
            actual_a = np.load(output / "amplitude_hologram.npy")
            actual_phase = np.load(output / "phase_hologram.npy")
            np.testing.assert_allclose(actual_a, amplitude.detach().numpy(), rtol=2e-5, atol=2e-6)
            np.testing.assert_allclose(actual_phase, phase.detach().numpy(), rtol=2e-5, atol=2e-5)
            self.assertTrue(np.all((actual_a >= 0) & (actual_a <= 4)))
            self.assertGreater(float(actual_a.std()), 0)
            config = json.loads((output / "run_config.json").read_text())
            self.assertEqual(config["methods"], {"Zh":"shifted","Z1":"shifted","Z2":None})
            self.assertEqual(config["train_batch_size"], 2)
            quality = json.loads((output / "quality_metrics.json").read_text())
            self.assertIn("full_asm_evaluation", quality)
            forward_args = forward.parse_args([
                "--data-dir", str(output), "--tile-size", "8", "--mask-delta-pixels", "1",
                "--zh", str(args.zh), "--z1", str(args.z1),
                "--batch-size", "2", "--device", "cpu", "--output-dir", str(root / "replay"),
            ])
            with contextlib.redirect_stdout(io.StringIO()):
                forward.run(forward_args)
            # 再生比較では、保存ホログラムの最適化条件にかかわらずZhは通常ASM。
            self.assertEqual(forward_args.method_zh, "asm")
            hybrid = make_incoherent_model(16, args.wavelength, args.pitch, args.zh, args.z1,
                                           method_zh="asm", method_z1="shifted", tile_size=8,
                                           mask_delta_pixels=1)
            expected = evaluate(hybrid, torch.from_numpy(actual_a), torch.from_numpy(actual_phase),
                                5, 2, 19)["Z1"]
            np.testing.assert_array_equal(np.load(root / "replay/shifted_intensity.npy"), expected.numpy())
            np.testing.assert_array_equal(np.load(root / "replay/full_asm_intensity.npy"),
                                          np.load(output / "full_asm_reconstructed.npy"))


if __name__ == "__main__":
    unittest.main()
