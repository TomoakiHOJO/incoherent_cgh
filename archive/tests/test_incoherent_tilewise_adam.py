import pytest
import torch

from optics.incoherent import (
    RandomTiledWavefrontReplay, make_incoherent_model, projected_step, screen_mse_terms,
)
from archive.optics.incoherent_tilewise_adam import TilewiseIncoherentAdam


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable"))])
def test_tilewise_adam_matches_full_screen_mse_and_moments(device):
    size, tile = 8, 4
    settings = dict(method_zh="shifted", method_z1="shifted", tile_size=tile)
    modes = [make_incoherent_model(size, 633e-9, 1e-5, .001, .002, execution_mode=mode,
                                   **settings).to(device) for mode in ("memory", "speed")]
    generator = torch.Generator().manual_seed(43)
    target = {"Z1": torch.linspace(.1, .9, size*size, device=device).reshape(size,size)}
    amplitude = torch.linspace(.5, 1.5, size*size, device=device).reshape(size,size)
    phase = torch.linspace(.1, 6., size*size, device=device).reshape(size,size)
    direct_params = [p.clone().requires_grad_() for p in (amplitude, phase)]
    deferred = TilewiseIncoherentAdam(modes[0], amplitude, phase, target,
                                     lr_amplitude=.02, lr_phase=.03)
    original = torch.optim.Adam([{"params":[direct_params[0]],"lr":.02},
                                 {"params":[direct_params[1]],"lr":.03}], fused=device=="cuda")
    for _ in range(2):
        source = RandomTiledWavefrontReplay(3, size, generator, tile_size=tile)
        materialized = []
        for (wave,) in source.batches(1, device):
            field = torch.empty(size, size, device=device, dtype=wave.dtype)
            for window in deferred.windows:
                field[window].copy_(wave[window])
            materialized.append(field)
        original.zero_grad(set_to_none=True)
        prediction = modes[1](*direct_params, torch.stack(materialized))["Z1"]
        expected = screen_mse_terms(prediction,target["Z1"])[0]
        expected.backward()
        projected_step(original, *direct_params)
        actual = deferred.step(source)
        torch.testing.assert_close(actual, expected)
        for actual_parameter, ref, moment, variance in zip(
                (amplitude, phase), direct_params, deferred.m, deferred.v):
            torch.testing.assert_close(actual_parameter, ref, atol=2e-6, rtol=1e-5)
            torch.testing.assert_close(moment, original.state[ref]["exp_avg"], atol=1e-8, rtol=3e-5)
            torch.testing.assert_close(variance, original.state[ref]["exp_avg_sq"], atol=1e-9, rtol=3e-5)
            assert actual_parameter.grad is None
