"""Regressions for device-resident incoherent ASM gradient accumulation."""
import pytest
import torch

from optics.incoherent import RandomTiledWavefrontReplay, projected_step
from archive.optics.tilewise_cgh import IncoherentTilewiseUpdate


@pytest.mark.parametrize("device", ["cpu", pytest.param(
    "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"),
)])
def test_full_asm_accumulates_all_wavefront_gradients_on_device(device, monkeypatch):
    n, tile = 16, 8
    rng = torch.Generator().manual_seed(42)
    amplitude = (.5 + torch.rand(n, n, generator=rng)).to(device)
    phase = (torch.rand(n, n, generator=rng) * (2 * torch.pi)).to(device)
    target = torch.rand(n, n, generator=rng).to(device)
    model = IncoherentTilewiseUpdate(amplitude, phase, target, tile, "asm", "asm")
    params = [p.clone().requires_grad_() for p in (amplitude, phase)]
    optimizer = torch.optim.Adam(params, lr=.05)
    replay_rng = torch.Generator().manual_seed(43)

    def forbid_cpu_copy(tensor, *args, **kwargs):
        raise AssertionError("Gradient accumulation must stay on the execution device")

    for _ in range(2):
        source = RandomTiledWavefrontReplay(
            3, n, replay_rng, tile_size=tile, generate_on_device=device == "cuda",
        )
        intensities = []
        for (wave,) in source.batches(1, device):
            full = torch.empty(n, n, dtype=torch.complex64, device=device)
            for window in model.windows:
                full[window] = wave[window]
            output = model.screen(model.zh(full * params[0]) * torch.exp(1j * params[1]))
            intensities.append(output.abs().square())
        optimizer.zero_grad(set_to_none=True)
        expected_loss = (torch.stack(intensities).mean(0) - target).square().mean()
        expected_loss.backward()

        with monkeypatch.context() as context:
            context.setattr(torch.Tensor, "cpu", forbid_cpu_copy)
            loss, residual = model.forward(None, source)
            gradients = model.backward(None, source, residual)
            assert all(g.device == amplitude.device for g in gradients)
            assert model.adam.iteration == optimizer.state.get(params[0], {}).get("step", 0)
            for actual, param in zip(gradients, params):
                torch.testing.assert_close(actual, param.grad, atol=3e-7, rtol=3e-5)
            model.update(gradients)

        projected_step(optimizer, *params)
        torch.testing.assert_close(loss, expected_loss, atol=3e-7, rtol=3e-5)
        for actual, param, moment, variance in zip(
                model.adam.parameters, params, model.adam.m, model.adam.v):
            torch.testing.assert_close(actual, param, atol=3e-6, rtol=3e-5)
            torch.testing.assert_close(moment, optimizer.state[param]["exp_avg"], atol=3e-8, rtol=3e-5)
            torch.testing.assert_close(variance, optimizer.state[param]["exp_avg_sq"], atol=3e-9, rtol=3e-5)
