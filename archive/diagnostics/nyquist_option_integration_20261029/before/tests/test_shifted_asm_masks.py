"""Selectable masks: numerical profiles, propagation paths and gradients."""
import unittest

import torch

from optics.shifted_asm import (
    TiledShiftedAngularSpectrum,
    shifted_asm_bandlimit_mask,
    shifted_asm_frequency_grid,
    shifted_asm_tile,
    tiled_shifted_asm,
)
from optics.shifted_asm_adjoint import shifted_asm_tile_adjoint
from optics.shifted_asm_patch import ShiftedASMPatchPropagator
from optics.shifted_asm_patch_manual import backward_patch, patch_loss_and_output_gradient
from optics.tiled_shifted_asm_sequential import SequentialTiledShiftedAngularSpectrum
from optics.tiled_inverse_ram import TiledInverseRamConfig, forward_pass


OPTIONS = (
    dict(mask_type="hard", boundary_weight=0),
    dict(mask_type="hard", boundary_weight=0.5),
    dict(mask_type="hard", boundary_weight=1),
    dict(mask_type="soft", mask_delta_pixels=1),
    dict(mask_type="inward", mask_delta_pixels=1),
)


class ShiftedAsmMaskTest(unittest.TestCase):
    def setUp(self):
        self.pitch = 10e-6
        self.grid = shifted_asm_frequency_grid(128, self.pitch)

    def dc_weight(self, x, y=0, **options):
        return float(shifted_asm_bandlimit_mask(
            *self.grid, wavelength=633e-9, z=0.03, pitch=self.pitch,
            shift_x=x*self.pitch, shift_y=y*self.pitch, **options,
        )[0, 0])

    def test_hard_boundary_choices_and_default(self):
        for boundary in (0, 0.5, 1):
            with self.subTest(boundary=boundary):
                self.assertEqual(self.dc_weight(0, boundary_weight=boundary), 1)
                self.assertEqual(self.dc_weight(64, boundary_weight=boundary), boundary)
                self.assertEqual(self.dc_weight(64, 64, boundary_weight=boundary), boundary**2)
                self.assertEqual(self.dc_weight(65, boundary_weight=boundary), 0)
        self.assertEqual(self.dc_weight(64), 0.5)
        self.assertEqual(self.dc_weight(64, 64), 0.25)

    def test_soft_profile_has_half_weight_at_original_boundary(self):
        # S=64, delta=16. Quarter-transition locations have known cos(pi/4) values.
        positions = (0, 48, 56, 64, 72, 80, 96)
        expected = (1, 1, 0.853553390593, 0.5, 0.146446609407, 0, 0)
        for location, value in zip(positions, expected):
            with self.subTest(location=location):
                self.assertAlmostEqual(self.dc_weight(location, mask_type="soft", mask_delta_pixels=16), value, places=6)
        self.assertEqual(self.dc_weight(64, 64, mask_type="soft", mask_delta_pixels=16), 0.25)

    def test_inward_profile_ends_at_original_boundary(self):
        for position, expected in ((0, 1), (32, 1), (48, 0.5), (64, 0), (80, 0)):
            with self.subTest(position=position):
                self.assertAlmostEqual(self.dc_weight(position, mask_type="inward", mask_delta_pixels=16), expected, places=6)

    def test_delta_is_in_gradient_pixel_units_not_fft_bins(self):
        # Changing pitch also changes delta metres; the same DC profile must remain.
        fx, fy = shifted_asm_frequency_grid(128, 5e-6)
        mask = shifted_asm_bandlimit_mask(fx, fy, wavelength=633e-9, z=0.03,
            pitch=5e-6, shift_x=72*5e-6, shift_y=0, mask_type="soft", mask_delta_pixels=16)
        self.assertAlmostEqual(float(mask[0, 0]), self.dc_weight(72, mask_type="soft", mask_delta_pixels=16), places=7)

    def test_invalid_mask_options(self):
        for options in (
            dict(mask_type="typo"), dict(boundary_weight=0.25),
            dict(boundary_weight=float("nan")),
            dict(mask_type="soft", mask_delta_pixels=0),
            dict(mask_type="inward", mask_delta_pixels=-1),
            dict(mask_type="soft", mask_delta_pixels=float("inf")),
            dict(mask_type="inward", mask_delta_pixels=float("nan")),
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.dc_weight(0, **options)

    def test_evanescent_samples_remain_zero(self):
        fx, fy = shifted_asm_frequency_grid(8, 1e-8)
        evanescent = fx.square()+fy.square() >= (633e-9)**-2
        for options in OPTIONS:
            with self.subTest(options=options):
                mask = shifted_asm_bandlimit_mask(fx, fy, wavelength=633e-9, z=0.03,
                    pitch=1e-8, shift_x=0, shift_y=0, **options)
                self.assertTrue(torch.isfinite(mask).all())
                self.assertTrue((mask[evanescent] == 0).all())
                self.assertEqual(mask.dtype, torch.float32)
                self.assertTrue(((mask >= 0) & (mask <= 1)).all())

    def test_batched_sequential_patch_and_ram_paths_agree(self):
        torch.manual_seed(2)
        phase = torch.randn(8, 8)
        amplitude = torch.tensor(0.8)
        field = amplitude*torch.exp(1j*phase)
        base = dict(tile_size=4, wavelength=633e-9, z=0.0003, pitch=self.pitch)
        for options in OPTIONS:
            with self.subTest(options=options):
                expected = tiled_shifted_asm(field, **base, **options)
                batched = TiledShiftedAngularSpectrum(field_size=8, **base, **options)(field)
                sequential = SequentialTiledShiftedAngularSpectrum(field_size=8, **base, **options)(field)
                patch = ShiftedASMPatchPropagator(field_size=8, patch_size=4, **base, **options)(field, 4, 0)
                ram = forward_pass(phase, amplitude, TiledInverseRamConfig(n=8, **base, **options))
                torch.testing.assert_close(batched, expected)
                torch.testing.assert_close(sequential, expected)
                torch.testing.assert_close(patch, expected[4:8, :4])
                torch.testing.assert_close(ram, expected)

    def test_bandlimit_false_bypasses_all_mask_choices(self):
        torch.manual_seed(3)
        tile = torch.complex(torch.randn(4, 4), torch.randn(4, 4))
        base = dict(wavelength=633e-9, z=0.0003, pitch=self.pitch,
                    shift_x=4*self.pitch, shift_y=-4*self.pitch, bandlimit=False)
        expected = shifted_asm_tile(tile, **base)
        for options in OPTIONS:
            with self.subTest(options=options):
                torch.testing.assert_close(shifted_asm_tile(tile, **base, **options), expected)

    def test_adjoint_inner_products_for_every_mask(self):
        torch.manual_seed(4)
        u = torch.complex(torch.randn(4, 4), torch.randn(4, 4))
        v = torch.complex(torch.randn(4, 4), torch.randn(4, 4))
        for options in OPTIONS:
            for shift in ((1, -2), (4, 4), (8, 0)):
                with self.subTest(options=options, shift=shift):
                    kw = dict(wavelength=633e-9, z=0.0003, pitch=self.pitch,
                              shift_x=shift[0]*self.pitch, shift_y=shift[1]*self.pitch, **options)
                    left = torch.vdot(shifted_asm_tile(u, **kw).flatten(), v.flatten())
                    right = torch.vdot(u.flatten(), shifted_asm_tile_adjoint(v, **kw).flatten())
                    torch.testing.assert_close(left, right, rtol=3e-5, atol=3e-5)

    def test_manual_patch_gradients_match_autograd_for_every_mask(self):
        torch.manual_seed(5)
        target = torch.rand(4, 4)
        for options in OPTIONS:
            with self.subTest(options=options):
                phase = torch.randn(8, 8, requires_grad=True)
                log_amplitude = torch.tensor(-0.2, requires_grad=True)
                amplitude = log_amplitude.exp()
                propagation = ShiftedASMPatchPropagator(8, 4, 4, 633e-9, 0.0003, self.pitch, **options)
                output = propagation(amplitude*torch.exp(1j*phase), 3, 2)
                loss = (output.abs().square()-target).square().mean()
                phase_grad, amplitude_grad = torch.autograd.grad(loss, (phase, log_amplitude))
                _, output_grad = patch_loss_and_output_gradient(output.detach(), target)
                manual_phase, manual_amplitude = backward_patch(phase.detach(), amplitude.detach(),
                    output_grad, 3, 2, propagation)
                torch.testing.assert_close(manual_phase, phase_grad, rtol=4e-5, atol=4e-6)
                torch.testing.assert_close(manual_amplitude, amplitude_grad, rtol=4e-5, atol=4e-6)


if __name__ == "__main__":
    unittest.main()
