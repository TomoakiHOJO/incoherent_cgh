"""保存ホログラムの切替と、波面内／波面間の加算順序を検証する。"""

import contextlib
import hashlib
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

from example_inc import tiled_shifted_asm as experiment
from optics.incoherent import IncoherentTiledTwoHologram, load_holograms, random_wavefronts
from optics.shifted_asm import tiled_shifted_asm


class IncoherentTiledForwardTest(unittest.TestCase):
    def test_matches_explicit_two_stage_tile_propagation_and_gradients(self):
        generator = torch.Generator().manual_seed(19)
        amplitude = torch.rand(8, 8, generator=generator).requires_grad_()
        phase = torch.rand(8, 8, generator=generator).requires_grad_()
        waves = random_wavefronts(3, 8, generator, "cpu")
        options = dict(tile_size=4, wavelength=633e-9, pitch=10e-6, pad_factor=2,
                       bandlimit=True, mask_type="soft", mask_delta_pixels=1.0,
                       nyquist_average=True)
        model = IncoherentTiledTwoHologram(8, zh=0.0001, z1=0.0002, **options)
        intensities = []
        for wave in waves:
            at_phase = tiled_shifted_asm(amplitude * wave, z=0.0001, **options)
            at_sensor = tiled_shifted_asm(torch.exp(1j * phase) * at_phase, z=0.0002, **options)
            intensities.append(at_sensor.abs().square())
        expected = torch.stack(intensities).mean(0)
        actual = model(amplitude, phase, waves)
        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=1e-6)
        expected_gradients = torch.autograd.grad(expected.square().mean(), (amplitude, phase))
        actual_gradients = torch.autograd.grad(actual.square().mean(), (amplitude, phase))
        for actual_gradient, expected_gradient in zip(actual_gradients, expected_gradients):
            torch.testing.assert_close(actual_gradient, expected_gradient, rtol=1e-4, atol=1e-7)

    def test_loader_preserves_arrays_and_rejects_scalar_or_invalid_amplitude(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            phase_path, amplitude_path = root / "phase.npy", root / "amplitude.npy"
            phase = np.linspace(-5, 10, 64, dtype=np.float32).reshape(8, 8)
            amplitude = np.linspace(0, 4, 64, dtype=np.float32).reshape(8, 8)
            np.save(phase_path, phase)
            np.save(amplitude_path, amplitude)
            loaded_a, loaded_phase = load_holograms(amplitude_path, phase_path)
            np.testing.assert_array_equal(loaded_a.numpy(), amplitude)
            np.testing.assert_array_equal(loaded_phase.numpy(), phase)
            for invalid in (np.array(1.0), np.ones((4, 4)), np.full((8, 8), -0.1),
                            np.full((8, 8), 4.1), np.full((8, 8), np.nan)):
                np.save(amplitude_path, invalid)
                with self.assertRaises(ValueError):
                    load_holograms(amplitude_path, phase_path)

    def test_switches_saved_holograms_without_modifying_sources(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for label, amplitude in (("first", 0.4), ("second", 1.2)):
                source = root / label
                source.mkdir()
                np.save(source / "amplitude_hologram.npy", np.full((16, 16), amplitude, dtype=np.float32))
                np.save(source / "phase_hologram.npy", np.zeros((16, 16), dtype=np.float32))
                np.save(source / "target_intensity.npy", np.full((16, 16), 0.3, dtype=np.float32))
                (source / "run_config.json").write_text(json.dumps({
                    "wavelength": 532e-9, "pitch": 8e-6, "geometry_schema": 2, "Zh": 0.0002, "Z1": 0.0004, "Z2": None,
                    "pad_factor": 2, "eval_wavefronts": 3, "eval_seed": 99,
                }))
            original = {p: hashlib.sha256(p.read_bytes()).hexdigest()
                        for label in ("first", "second") for p in (root / label).iterdir()}
            args = experiment.parse_args(["--data-dir", str(root / "first"), "--tile-size", "8",
                                          "--zh", "0.0002", "--z1", "0.0004",
                                          "--batch-size", "2", "--mask-delta-pixels", "1"])
            with patch.object(experiment, "PROJECT_ROOT", root), contextlib.redirect_stdout(io.StringIO()):
                experiment.run(args)
            output = root / "outputs_inc/tiled_shifted_asm/first"
            config = json.loads((output / "run_config.json").read_text())
            self.assertEqual(config["wavefronts"], 3)
            self.assertEqual(config["seed"], 99)
            self.assertEqual(config["wavelength"], 532e-9)
            self.assertEqual(config["Zh"], 0.0002)
            self.assertFalse(config["holograms_optimized"])
            for name in ("full_asm_intensity.npy", "shifted_intensity.npy", "intensity_difference.npy", "comparison.png"):
                self.assertTrue((output / name).is_file())
            first = np.load(output / "full_asm_intensity.npy")
            # 個別ファイル指定も可能。同じ光学条件で別のホログラムを再生する。
            args = experiment.parse_args([
                "--data-dir", str(root / "first"), "--tile-size", "8", "--mask-delta-pixels", "1",
                "--zh", "0.0002", "--z1", "0.0004",
                "--amplitude-path", str(root / "second/amplitude_hologram.npy"),
                "--phase-path", str(root / "second/phase_hologram.npy"),
                "--output-dir", str(root / "alternative"),
            ])
            with contextlib.redirect_stdout(io.StringIO()):
                experiment.run(args)
            second = np.load(root / "alternative/full_asm_intensity.npy")
            # 振幅3倍なので、両段伝播後の強度は9倍になる。
            np.testing.assert_allclose(second, 9 * first, rtol=2e-6, atol=1e-6)
            for path, digest in original.items():
                self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), digest)


if __name__ == "__main__":
    unittest.main()
