"""Check that uncached tile recomputation differentiates the same patch loss."""
import unittest
from types import SimpleNamespace

import torch

from optics.image_utils import overlapping_patch_mse
from optics.propagation import MemoryEfficientAngularSpectrum
from optics.shifted_asm import ShiftedASMBaseTransfer, shifted_asm_bandlimit_mask
from optics.shifted_asm_patch import ShiftedASMPatchPropagator
from optics.shifted_asm_patch_recompute import RecomputedPatchMSE


class RecomputedPatchMSETest(unittest.TestCase):
    def test_boundary_patch_and_accumulation_match_direct_autograd(self):
        rng = torch.Generator().manual_seed(17)
        phase = torch.rand(8, 8, generator=rng, dtype=torch.float64).requires_grad_()
        alpha = torch.tensor(.1, dtype=torch.float64, requires_grad=True)
        target = torch.rand(8, 8, generator=rng, dtype=torch.float64)
        op = ShiftedASMPatchPropagator(8, 4, 4, 633e-9, .0003, 10e-6,
                                       allow_partial=True, mask_type="soft",
                                       mask_delta_pixels=1, nyquist_average=True)
        origins = [(0, 4), (-2, 6)]
        direct = [overlapping_patch_mse(op(alpha.exp()*torch.exp(1j*phase), *xy).abs().square(),
                                        target, *xy) for xy in origins]
        expected = torch.autograd.grad(sum(direct), (phase, alpha))
        for cached in (True, False):
            phase.grad = alpha.grad = None
            method = RecomputedPatchMSE(op, cache_transfers=cached)
            for xy, loss in zip(origins, direct):
                torch.testing.assert_close(method.loss_backward(phase, alpha, target, xy), loss)
            for actual, ref in zip((phase.grad, alpha.grad), expected):
                torch.testing.assert_close(actual, ref, rtol=1e-12, atol=1e-12)
            self.assertEqual(op._cached_transfers.numel(), 4*8*8 if cached else 0)

    def test_base_transfer_is_reused_across_patch_origins(self):
        phase = torch.linspace(0, 6, 64, dtype=torch.float32).view(8, 8).requires_grad_()
        alpha = torch.zeros((), requires_grad=True)
        target = torch.ones_like(phase)
        propagation = ShiftedASMPatchPropagator(
            8, 4, 4, 633e-9, 0.0003, 10e-6, allow_partial=True,
            mask_type="soft", mask_delta_pixels=1, nyquist_average=True,
        )
        reference = RecomputedPatchMSE(propagation)
        cached = RecomputedPatchMSE(propagation, cache_base_transfer=True)
        for origin in ((1, 2), (-2, 6)):
            phase.grad = alpha.grad = None
            expected_loss = reference.loss_backward(phase, alpha, target, origin)
            expected_phase, expected_alpha = phase.grad, alpha.grad
            phase.grad = alpha.grad = None
            actual_loss = cached.loss_backward(phase, alpha, target, origin)
            torch.testing.assert_close(actual_loss, expected_loss)
            torch.testing.assert_close(phase.grad, expected_phase)
            torch.testing.assert_close(alpha.grad, expected_alpha)
            self.assertEqual(propagation._cached_transfers.numel(), 0)
            if origin == (1, 2):
                base = cached.base_transfer._base
            else:
                self.assertIs(cached.base_transfer._base, base)

    def test_memory_and_speed_match_with_same_float32_mask(self):
        rng = torch.Generator().manual_seed(17)
        propagation = ShiftedASMPatchPropagator(
            12, 4, 4, 633e-9, 0.002, 10e-6, allow_partial=True,
            mask_type="soft", mask_delta_pixels=1, nyquist_average=True,
        )
        target = torch.rand(12, 12, generator=rng)
        memory = RecomputedPatchMSE(
            propagation, cache_base_transfer=True, memory_priority=True,
        )
        speed = ShiftedASMBaseTransfer(mask_dtype=torch.float32, phase_dtype=torch.float32)
        for uniform in (False, True):
            initial = torch.zeros_like(target) if uniform else torch.rand(12, 12, generator=rng) * 6
            phase = initial.requires_grad_()
            alpha = torch.tensor(0.1, requires_grad=True)
            for origin in ((4, 4), (3, 5), (-2, 10)):
                with self.subTest(uniform=uniform, origin=origin):
                    phase.grad = alpha.grad = None
                    field = alpha.exp() * torch.exp(1j * phase)
                    output = propagation(field, *origin, base_transfer=speed)
                    intensity = output.abs().square()
                    loss = overlapping_patch_mse(intensity, target, *origin)
                    expected = torch.autograd.grad(loss, (phase, alpha))
                    patch = memory.forward_patch(phase, alpha, target, origin)
                    base = memory.base_transfer._base.clone()
                    actual_loss = memory.loss_backward(phase, alpha, target, origin)
                    torch.testing.assert_close(patch, output, rtol=3e-6, atol=3e-7)
                    torch.testing.assert_close(patch.abs().square(), intensity, rtol=3e-6, atol=3e-7)
                    torch.testing.assert_close(actual_loss, loss, rtol=3e-6, atol=3e-7)
                    for actual, ref in zip((phase.grad, alpha.grad), expected):
                        torch.testing.assert_close(actual, ref, rtol=3e-5, atol=3e-7)
                    torch.testing.assert_close(memory.base_transfer._base, base, rtol=0, atol=0)
                    self.assertEqual(propagation._cached_transfers.numel(), 0)

    def test_float32_transfer_matches_unshifted_asm_before_masking(self):
        size, pitch, wavelength, distance = 16, 1e-5, 633e-9, .03
        config = SimpleNamespace(nx=size, ny=size, lambdas=wavelength)
        for device in ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",):
            with self.subTest(device=device), torch.device(device):
                asm = MemoryEfficientAngularSpectrum(
                    config, distance, pitch, pitch, transfer_phase_dtype=torch.float32,
                )
                prop = ShiftedASMPatchPropagator(
                    size, size, size, wavelength, distance, pitch, mask_type="soft",
                )
                c = RecomputedPatchMSE(prop, cache_base_transfer=True, memory_priority=True)
                transfer = c._base_tile_transfer((0, 0), 0, 0, torch.complex64, torch.device(device))
                self.assertEqual(c.base_transfer._frequency.dtype, torch.float32)
                self.assertEqual(asm.otf.dtype, torch.complex64)
                self.assertEqual(transfer.dtype, torch.complex64)
                torch.testing.assert_close(c.base_transfer._base, asm.otf, rtol=2e-6, atol=2e-6)

    def test_full_screen_loss_and_gradients_match_direct(self):
        rng = torch.Generator().manual_seed(42)
        size, tile = 12, 4
        propagation = ShiftedASMPatchPropagator(
            size, tile, tile, 633e-9, 0.002, 10e-6, mask_type="soft",
            mask_delta_pixels=1, nyquist_average=True,
        )
        memory = RecomputedPatchMSE(
            propagation, cache_base_transfer=True, memory_priority=True,
        )
        phase = (6 * torch.rand(size, size, generator=rng)).requires_grad_()
        alpha = torch.tensor(0.1, requires_grad=True)
        target = torch.rand(size, size, generator=rng)
        field = alpha.exp() * torch.exp(1j * phase)
        base_transfer = ShiftedASMBaseTransfer(mask_dtype=torch.float32, phase_dtype=torch.float32)
        rows = []
        for top in range(0, size, tile):
            rows.append(torch.cat([
                propagation(field, top, left, base_transfer=base_transfer).abs().square()
                for left in range(0, size, tile)
            ], dim=1))
        intensity = torch.cat(rows, dim=0)
        loss = (intensity - target).square().mean()
        expected = torch.autograd.grad(loss, (phase, alpha))

        actual_loss = memory.full_loss_backward(phase, alpha, target)
        torch.testing.assert_close(actual_loss, loss)
        torch.testing.assert_close(memory.full_intensity(phase, alpha, target), intensity)
        for actual, ref in zip((phase.grad, alpha.grad), expected):
            torch.testing.assert_close(actual, ref, rtol=3e-5, atol=3e-7)
        self.assertEqual(propagation._cached_transfers.numel(), 0)

    def test_soft_mask_workspace_reuse_preserves_nyquist_and_nonpropagating_bins(self):
        for size in (7, 8):
            # At this pitch the grid includes nonpropagating frequencies.
            pitch = 2.5e-7
            frequency = torch.fft.fftfreq(size, d=pitch, dtype=torch.float32)
            fx, fy = torch.meshgrid(frequency, frequency, indexing="ij")
            options = dict(wavelength=633e-9, z=1.2e-6, pitch=pitch,
                           shift_x=2*pitch, shift_y=-pitch, mask_type="soft",
                           mask_delta_pixels=1, nyquist_average=True)
            with self.subTest(size=size):
                expected = shifted_asm_bandlimit_mask(fx, fy, **options)
                actual = shifted_asm_bandlimit_mask(fx, fy, **options, _reuse_workspace=True)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
