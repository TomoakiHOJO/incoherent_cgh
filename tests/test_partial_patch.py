import unittest
from unittest.mock import Mock

import torch
import torch.nn.functional as functional

from examples.inverseAwithtile_random_patch2 import select_random_patch
from optics.image_utils import overlapping_patch_mse
from optics.shifted_asm_patch import ShiftedASMPatchPropagator, propagate_to_patch


class PartialPatchLossTest(unittest.TestCase):
    def test_sampler_includes_both_endpoints_without_wraparound(self):
        generator = Mock()
        generator.randint.side_effect = [-63, 255]

        self.assertEqual(select_random_patch(256, 64, generator), (-63, 255))
        self.assertEqual(generator.randint.call_args_list,
                         [unittest.mock.call(-63, 255), unittest.mock.call(-63, 255)])

    def test_corner_has_one_valid_pixel_and_fixed_4096_denominator(self):
        target = torch.ones((256, 256), dtype=torch.float64)
        for origin, index in [((-63, -63), (63, 63)), ((-63, 255), (63, 0)),
                              ((255, -63), (0, 63)), ((255, 255), (0, 0))]:
            with self.subTest(origin=origin):
                predicted = torch.full((64, 64), 1000., dtype=torch.float64)
                predicted[index] = 0
                predicted.requires_grad_()
                loss = overlapping_patch_mse(predicted, target, *origin)
                self.assertEqual(loss.item(), 1/4096)
                loss.backward()
                self.assertEqual(torch.count_nonzero(predicted.grad).item(), 1)
                self.assertEqual(predicted.grad[index].item(), -2/4096)

    def test_offset_crop_and_gradient_match_pixel_coordinates(self):
        target = torch.arange(256**2, dtype=torch.float64).reshape(256, 256)/1000
        predicted = (torch.arange(64**2, dtype=torch.float64).reshape(64, 64)/1000).requires_grad_()
        rows, cols = torch.meshgrid(torch.arange(64)-20, torch.arange(64)+240, indexing="ij")
        valid = (rows >= 0) & (rows < 256) & (cols >= 0) & (cols < 256)
        self.assertEqual(valid.sum().item(), 44*16)
        errors = predicted.detach()[valid]-target[rows[valid], cols[valid]]
        expected_gradient = torch.zeros_like(predicted)
        expected_gradient[valid] = 2*errors/4096

        loss = overlapping_patch_mse(predicted, target, -20, 240)
        loss.backward()

        torch.testing.assert_close(loss, errors.square().sum()/4096, rtol=0, atol=1e-12)
        torch.testing.assert_close(predicted.grad, expected_gradient, rtol=0, atol=0)

    def test_interior_loss_and_gradient_match_previous_mean(self):
        generator = torch.Generator().manual_seed(42)
        target = torch.rand((16, 16), generator=generator, dtype=torch.float64)
        predicted = torch.rand((4, 4), generator=generator, dtype=torch.float64, requires_grad=True)
        actual = overlapping_patch_mse(predicted, target, 5, 7)
        previous = (predicted-target[5:9, 7:11]).square().mean()
        self.assertEqual(actual.item(), previous.item())
        torch.testing.assert_close(torch.autograd.grad(actual, predicted)[0],
                                   torch.autograd.grad(previous, predicted)[0], rtol=0, atol=0)

    def test_all_origins_give_equal_expected_weight_to_every_target_pixel(self):
        # Exhaust all origins for a small field. For a patch-independent test
        # intensity, the accumulated objective and gradient must weight all
        # target pixels equally, including corners. No Monte Carlo tolerance.
        n, p = 7, 3
        target = torch.arange(1, n*n+1, dtype=torch.float64).reshape(n, n).requires_grad_()
        total = sum(overlapping_patch_mse(torch.zeros((p, p), dtype=torch.float64),
                                         target, r, c)
                    for r in range(1-p, n) for c in range(1-p, n))
        torch.testing.assert_close(total, target.square().sum(), rtol=1e-14, atol=1e-12)
        total.backward()
        torch.testing.assert_close(target.grad, 2*target.detach(), rtol=1e-14, atol=1e-12)

    def test_no_overlap_is_rejected(self):
        for origin in ((-64, 0), (0, -64), (256, 0), (0, 256)):
            with self.subTest(origin=origin), self.assertRaises(ValueError):
                overlapping_patch_mse(torch.zeros(64, 64), torch.ones(256, 256), *origin)


class PartialPatchPropagationTest(unittest.TestCase):
    def test_partial_field_and_gradient_match_existing_padded_field_control(self):
        options = dict(tile_size=4, patch_size=4, wavelength=633e-9,
                       z=.0003, pitch=1e-5, pad_factor=2, bandlimit=True)
        generator = torch.Generator().manual_seed(42)
        field = torch.randn((8, 8), generator=generator, dtype=torch.complex128, requires_grad=True)
        # The control uses the old, strictly interior propagator on a field
        # with one all-zero tile added on each side. Coordinates shift by +4.
        # Extra input tiles contribute zero; every original shift is unchanged.
        padded = functional.pad(field, (4, 4, 4, 4))
        for mode in (dict(mask_type="hard", boundary_weight=1),
                     dict(mask_type="hard", boundary_weight=.5),
                     dict(mask_type="soft", mask_delta_pixels=1),
                     dict(mask_type="inward", mask_delta_pixels=1)):
            model = ShiftedASMPatchPropagator(field_size=8, allow_partial=True, **options, **mode)
            for top, left in ((-3, -3), (-2, 7), (7, 7), (1, 1)):
                with self.subTest(mode=mode, origin=(top, left)):
                    actual = model(field, top, left)
                    expected = propagate_to_patch(padded, top+4, left+4, **options, **mode)
                    torch.testing.assert_close(actual, expected, rtol=1e-13, atol=1e-13)
                    actual_grad = torch.autograd.grad(actual.abs().square().sum(), field,
                                                      retain_graph=True)[0]
                    expected_grad = torch.autograd.grad(expected.abs().square().sum(), field,
                                                        retain_graph=True)[0]
                    torch.testing.assert_close(actual_grad, expected_grad, rtol=1e-12, atol=1e-12)

    def test_default_rejects_partial_and_opt_in_rejects_disjoint_windows(self):
        options = dict(field_size=8, tile_size=4, patch_size=4,
                       wavelength=633e-9, z=.0003, pitch=1e-5)
        field = torch.ones((8, 8), dtype=torch.complex64)
        strict = ShiftedASMPatchPropagator(**options)
        partial = ShiftedASMPatchPropagator(**options, allow_partial=True)
        for origin in ((-3, 0), (0, 7)):
            with self.subTest(origin=origin), self.assertRaises(ValueError):
                strict(field, *origin)
        for origin in ((-4, 0), (0, -4), (8, 0), (0, 8)):
            with self.subTest(origin=origin), self.assertRaises(ValueError):
                partial(field, *origin)


if __name__ == "__main__":
    unittest.main()
