"""Shared patch transfers preserve the old per-wavefront propagation and gradients."""
import unittest
from unittest.mock import patch
import torch
from optics.shifted_asm_patch import ShiftedASMPatchPropagator, propagate_to_patch


class SharedPatchTransferTest(unittest.TestCase):
    def model(self, **kwargs):
        return ShiftedASMPatchPropagator(
            8, 4, 4, 633e-9, .0003, 10e-6, allow_partial=True,
            mask_type='soft', mask_delta_pixels=1, nyquist_average=True, **kwargs)

    def test_batched_fields_and_gradients_match_uncached_single_wavefronts(self):
        gen = torch.Generator().manual_seed(138)
        for dtype in (torch.complex64, torch.complex128):
            model = self.model()
            fields = torch.randn((2, 3, 8, 8), generator=gen, dtype=dtype, requires_grad=True)
            for origin in ((-3, 7), (0, 4), (2, 1)):
                actual = model(fields, *origin)
                expected = torch.stack([propagate_to_patch(
                    f, *origin, tile_size=4, patch_size=4, wavelength=633e-9,
                    z=.0003, pitch=10e-6, allow_partial=True, mask_type='soft',
                    mask_delta_pixels=1, nyquist_average=True)
                    for f in fields.reshape(-1, 8, 8)]).reshape(2, 3, 4, 4)
                tol = dict(rtol=2e-5, atol=2e-6) if dtype == torch.complex64 else dict(rtol=1e-12, atol=1e-12)
                torch.testing.assert_close(actual, expected, **tol)
                grad = torch.autograd.grad(actual.abs().square().mean(), fields)[0]
                ref = torch.autograd.grad(expected.abs().square().mean(), fields)[0]
                torch.testing.assert_close(grad, ref, **tol)

    def test_cache_is_shared_bounded_and_invalidated_by_origin_dtype_and_mask(self):
        from optics.shifted_asm import shifted_asm_transfer_function
        model = self.model()
        field = torch.ones((3, 8, 8), dtype=torch.complex64)
        with patch('optics.shifted_asm_patch.shifted_asm_transfer_function', wraps=shifted_asm_transfer_function) as build:
            model(field, 0, 0)
            self.assertEqual(build.call_count, 4)
            model(field[:1], 0, 0)
            self.assertEqual(build.call_count, 4)
            model(field, 1, 0)
            self.assertEqual(build.call_count, 8)
            model(field.to(torch.complex128), 1, 0)
            self.assertEqual(build.call_count, 12)
            model.mask_delta_pixels = 2
            model(field.to(torch.complex128), 1, 0)
            self.assertEqual(build.call_count, 16)
        self.assertEqual(model._cached_transfers.shape, (4, 8, 8))
        self.assertFalse(model._cached_transfers.requires_grad)
        self.assertNotIn('_cached_transfers', model.state_dict())
        model.clear_cache()
        self.assertEqual(model._cached_transfers.numel(), 0)

    def test_inference_cache_is_safe_for_later_backward_and_changed_origin(self):
        model = self.model()
        fields = torch.ones((2, 8, 8), dtype=torch.complex64, requires_grad=True)
        with torch.inference_mode():
            model(fields, 0, 0)
        first = model(fields, 0, 0)
        # Changing the cache must not invalidate H saved by an earlier graph.
        second = model(fields, 1, 1)
        (first.abs().square().mean() + second.abs().square().mean()).backward()
        self.assertTrue(torch.isfinite(fields.grad).all())

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cache_follows_module_device_changes_and_matches_cpu_reference(self):
        model = self.model()
        fields = torch.randn((3, 8, 8), generator=torch.Generator().manual_seed(65),
                             dtype=torch.complex64)
        reference = model(fields, -2, 5)
        model.cuda()
        actual = model(fields.cuda(), -2, 5)
        self.assertEqual(model._cached_transfers.device.type, 'cuda')
        torch.testing.assert_close(actual.cpu(), reference, rtol=2e-5, atol=2e-6)
        model.cpu()
        torch.testing.assert_close(model(fields, -2, 5), reference, rtol=0, atol=0)

    def test_bad_fields_and_origins_fail_even_after_cache_hit(self):
        model = self.model()
        model(torch.ones(8, 8, dtype=torch.complex64), 0, 0)
        for invalid in (torch.ones(8, 8), torch.ones(7, 8, dtype=torch.complex64), torch.ones(8, dtype=torch.complex64)):
            with self.assertRaises((ValueError, TypeError)):
                model(invalid, 0, 0)
        with self.assertRaises(ValueError):
            model(torch.ones(8, 8, dtype=torch.complex64), -4, 0)


if __name__ == '__main__':
    unittest.main()
