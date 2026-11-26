import torch
import pytest

from optics.incoherent import RandomTiledWavefrontReplay, projected_step
from archive.optics.ssd_asm import SSDIncoherentASM
from archive.optics.tilewise_cgh import make_full_asm


@pytest.mark.parametrize("wavefronts", (1, 3))
def test_ssd_asm_matches_autograd_across_adam_updates(tmp_path, wavefronts):
    n, tile = 16, 8
    target = torch.rand(n, n, generator=torch.Generator().manual_seed(11))
    model = SSDIncoherentASM(tmp_path, n, tile, "cpu")
    model.initialize(target.numpy())
    params = [torch.from_numpy(p.copy()).requires_grad_() for p in model.parameters]
    adam = torch.optim.Adam(params, lr=.05)
    zh = make_full_asm(n, 633e-9, .03, 1e-5, "cpu")
    z1 = make_full_asm(n, 633e-9, .05, 1e-5, "cpu")
    rng = torch.Generator().manual_seed(43)

    for _ in range(2):
        source = RandomTiledWavefrontReplay(wavefronts, n, rng, tile_size=tile)
        intensities = []
        for (wave,) in source.batches(1, "cpu"):
            incident = torch.empty(n, n, dtype=torch.complex64)
            for rows in model.asm.strips:
                for columns in model.asm.strips:
                    incident[rows, columns] = wave[rows, columns]
            phase_input = zh(incident * params[0])
            screen = z1(phase_input * torch.exp(1j * params[1]))
            intensities.append(screen.abs().square())

        adam.zero_grad(set_to_none=True)
        expected = (torch.stack(intensities).mean(dim=0) - target).square().mean()
        expected.backward()
        loss = model.forward(source)
        model.backward(source)
        torch.testing.assert_close(loss, expected)
        for actual, param in zip(model.gradients, params):
            torch.testing.assert_close(torch.from_numpy(actual), param.grad, atol=3e-8, rtol=2e-5)

        projected_step(adam, *params)
        model.update()
        for actual, first, second, param in zip(
                model.parameters, model.moments, model.variances, params):
            torch.testing.assert_close(torch.from_numpy(actual), param, atol=2e-6, rtol=2e-5)
            torch.testing.assert_close(torch.from_numpy(first), adam.state[param]["exp_avg"])
            torch.testing.assert_close(torch.from_numpy(second), adam.state[param]["exp_avg_sq"])
