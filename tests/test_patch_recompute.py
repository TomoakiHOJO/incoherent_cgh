"""Check that uncached tile recomputation differentiates the same patch loss."""
import unittest

import torch

from optics.image_utils import overlapping_patch_mse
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
