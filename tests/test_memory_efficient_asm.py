"""Check the full-window memory path against direct autograd."""

import unittest
from types import SimpleNamespace

import torch

from optics.propagation import AngularSpectrum, MemoryEfficientAngularSpectrum


class MemoryEfficientASMTest(unittest.TestCase):
    def test_complex_field_and_adam_match_direct(self):
        rng = torch.Generator().manual_seed(42)
        cfg = SimpleNamespace(nx=11, ny=8, lambdas=633e-9)
        target = torch.rand(11, 8, generator=rng)
        for pad_factor in (1, 2, 3):
            direct = AngularSpectrum(cfg, .03, 1e-5, 1.2e-5, pad_factor)
            memory = MemoryEfficientAngularSpectrum(cfg, .03, 1e-5, 1.2e-5, pad_factor)
            transfer_before = memory.otf.clone()
            for dtype in (torch.float32, torch.float64):
                with self.subTest(pad_factor=pad_factor, dtype=dtype):
                    initial = torch.rand(11, 8, dtype=dtype, generator=rng) * 6
                    phases = [initial.clone().requires_grad_() for _ in range(2)]
                    amplitudes = [torch.tensor(.1, dtype=dtype, requires_grad=True) for _ in range(2)]
                    optimizers = [torch.optim.Adam([p, a], lr=.02)
                                  for p, a in zip(phases, amplitudes)]
                    for _ in range(2):
                        values = []
                        for prop, phase, alpha, opt in zip(
                            (direct, memory), phases, amplitudes, optimizers,
                        ):
                            opt.zero_grad(set_to_none=True)
                            wave = prop(alpha.exp() * torch.exp(1j * phase))
                            loss = (wave.abs().square() - target).square().mean()
                            loss.backward()
                            opt.step()
                            values.append((wave, loss, phase.grad, alpha.grad, phase, alpha))
                        for ref, actual in zip(*values):
                            torch.testing.assert_close(actual, ref)
            torch.testing.assert_close(memory.otf, transfer_before, rtol=0, atol=0)
