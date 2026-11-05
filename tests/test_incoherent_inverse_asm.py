"""2段伝播の数値勾配、インコヒーレント平均、振幅射影を検証する。"""

import unittest

import matplotlib
import torch

matplotlib.use("Agg")

from optics.incoherent import (
    IncoherentTwoHologram,
    evaluate,
    projected_step,
    random_wavefronts,
)
from optics.image_utils import mean_squared_error


class IncoherentInverseASMTest(unittest.TestCase):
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
