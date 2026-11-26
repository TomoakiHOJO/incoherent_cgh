import unittest

import torch

from optics.shifted_asm import (
    TiledShiftedAngularSpectrum,
    center_pad_shifted_asm_tile,
    shifted_asm_bandlimit_mask,
    shifted_asm_frequency_grid,
    shifted_asm_tile,
    tiled_shifted_asm,
)


class ShiftedAsmUtilitiesTest(unittest.TestCase):
    def test_center_padding_matches_pad_factor_one_and_two(self):
        tile = torch.arange(16).reshape(4, 4)

        same_size, same_offset = center_pad_shifted_asm_tile(tile, 1)
        padded, offset = center_pad_shifted_asm_tile(tile, 2)

        self.assertEqual(same_offset, 0)
        torch.testing.assert_close(same_size, tile)
        self.assertEqual(offset, 2)
        self.assertEqual(tuple(padded.shape), (8, 8))
        torch.testing.assert_close(padded[2:6, 2:6], tile)
        self.assertEqual(torch.count_nonzero(padded[:2]).item(), 0)

    def test_bandlimit_is_unchanged_away_from_exact_boundaries(self):
        fft_size = 128
        pitch = 10e-6
        wavelength = 633e-9
        z = 0.03
        shift_x = 64 * pitch
        shift_y = 0.0
        FX, FY = shifted_asm_frequency_grid(fft_size, pitch)

        actual = shifted_asm_bandlimit_mask(
            FX,
            FY,
            wavelength=wavelength,
            z=z,
            pitch=pitch,
            shift_x=shift_x,
            shift_y=shift_y,
        )

        radicand = wavelength**-2 - FX.square() - FY.square()
        propagating = radicand > 0
        fz = torch.sqrt(torch.clamp(radicand, min=0))
        safe_fz = torch.where(propagating, fz, torch.ones_like(fz))
        expected = (
            propagating
            & ((shift_x - z * FX / safe_fz).abs() <= fft_size * pitch / 2)
            & ((shift_y - z * FY / safe_fz).abs() <= fft_size * pitch / 2)
        )

        away_from_boundary = (
            ((shift_x - z * FX / safe_fz).abs() != fft_size * pitch / 2)
            & ((shift_y - z * FY / safe_fz).abs() != fft_size * pitch / 2)
        )
        self.assertEqual(actual.dtype, torch.float32)
        self.assertTrue(expected[away_from_boundary].any())
        self.assertTrue((~expected[away_from_boundary]).any())
        torch.testing.assert_close(
            actual[away_from_boundary], expected[away_from_boundary].float()
        )

    def test_dc_boundary_contributions_sum_to_four_in_two_dimensions(self):
        pitch = 10e-6
        FX, FY = shifted_asm_frequency_grid(128, pitch)
        weights = []
        for shift_x in (-64, 0, 64):
            for shift_y in (-64, 0, 64):
                mask = shifted_asm_bandlimit_mask(
                    FX, FY, wavelength=633e-9, z=0.03, pitch=pitch,
                    shift_x=shift_x * pitch, shift_y=shift_y * pitch,
                )
                weights.append(mask[0, 0])
        expected = torch.tensor([
            [0.25, 0.5, 0.25], [0.5, 1.0, 0.5], [0.25, 0.5, 0.25],
        ])
        actual = torch.stack(weights).reshape(3, 3)
        torch.testing.assert_close(actual, expected)
        self.assertEqual(float(actual.sum()), 4.0)

    def test_non_dc_samples_on_a_boundary_also_receive_half_weight(self):
        pitch = 10e-6
        FX, FY = shifted_asm_frequency_grid(128, pitch)
        mask = shifted_asm_bandlimit_mask(
            FX, FY, wavelength=633e-9, z=0.03, pitch=pitch,
            shift_x=64 * pitch, shift_y=64 * pitch,
        )
        # FX=0, FY!=0: one slope is on the boundary, the other is inside.
        self.assertEqual(float(mask[0, 1]), 0.5)
        self.assertEqual(float(mask[1, 0]), 0.5)
        self.assertEqual(float(mask[1, 1]), 1.0)
        self.assertEqual(float(mask[0, -1]), 0.0)

    def test_uniform_field_central_tile_has_unit_intensity(self):
        # With these small tiles only DC passes. The old full endpoints gave
        # (9/4)^2 intensity in the central tile of a uniform unit field.
        result = tiled_shifted_asm(
            torch.ones((12, 12), dtype=torch.complex64),
            tile_size=4, wavelength=633e-9, z=0.03, pitch=10e-6,
        )
        torch.testing.assert_close(
            result[4:8, 4:8].abs().square(), torch.ones((4, 4)),
            rtol=1e-6, atol=1e-6,
        )

    def test_propagation_accepts_pad_factor_one_and_two(self):
        tile = torch.ones((4, 4), dtype=torch.complex64)
        for pad_factor in (1, 2):
            result = shifted_asm_tile(
                tile,
                wavelength=633e-9,
                z=0.03,
                pitch=10e-6,
                shift_x=0.0,
                shift_y=0.0,
                pad_factor=pad_factor,
            )
            self.assertEqual(tuple(result.shape), (4, 4))
            self.assertTrue(torch.isfinite(result).all())

    def test_tiled_propagation_is_differentiable(self):
        phase = torch.zeros((4, 4), requires_grad=True)
        field = torch.exp(1j * phase)

        result = tiled_shifted_asm(
            field,
            tile_size=2,
            wavelength=633e-9,
            z=0.03,
            pitch=10e-6,
            pad_factor=2,
            bandlimit=True,
        )
        result.abs().square().sum().backward()

        self.assertEqual(tuple(result.shape), (4, 4))
        self.assertIsNotNone(phase.grad)
        self.assertTrue(torch.isfinite(phase.grad).all())

    def test_tiled_propagation_rejects_incompatible_tile_size(self):
        field = torch.ones((5, 5), dtype=torch.complex64)
        with self.assertRaisesRegex(ValueError, "divisible"):
            tiled_shifted_asm(
                field,
                tile_size=2,
                wavelength=633e-9,
                z=0.03,
                pitch=10e-6,
            )

    def test_precomputed_tiled_propagator_matches_function(self):
        torch.manual_seed(0)
        phase = torch.rand((4, 4))
        field = torch.exp(1j * phase)
        expected = tiled_shifted_asm(
            field,
            tile_size=2,
            wavelength=633e-9,
            z=0.03,
            pitch=10e-6,
            pad_factor=2,
            bandlimit=True,
        )
        propagator = TiledShiftedAngularSpectrum(
            field_size=4,
            tile_size=2,
            wavelength=633e-9,
            z=0.03,
            pitch=10e-6,
            pad_factor=2,
            bandlimit=True,
        )

        torch.testing.assert_close(propagator(field), expected)


if __name__ == "__main__":
    unittest.main()
