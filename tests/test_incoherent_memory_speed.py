import pytest
import torch

from optics.incoherent import (
    RandomTiledWavefrontReplay, RandomWavefrontReplay, incoherent_mse_backward, make_incoherent_model, projected_step,
    random_wavefronts, screen_mse_terms,
)


@pytest.mark.parametrize("geometry", [
    ("asm", "asm", "asm", {}, True),
    ("asm", "sampled_shifted", "shifted", {"Z1": (-2, 5)}, True),
    ("shifted", "sampled_shifted", "sampled_shifted",
     {"Z1": (1, 3), "Z2": (7, -2)}, True),
    ("shifted", "shifted", "asm", {}, False),
])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable"))])
def test_matched_modes(geometry, device):
    zh, z1, z2, patches, bandlimit = geometry
    generator = torch.Generator().manual_seed(21)
    n = 8
    amplitude = torch.rand(n, n, generator=generator, device="cpu").to(device)
    phase = (2 * torch.pi * torch.rand(n, n, generator=generator)).to(device)
    targets = {name: torch.rand(n, n, generator=generator).to(device) for name in ("Z1", "Z2")}
    waves = random_wavefronts(3, n, generator, "cpu")
    scales = {"Z1": 1.4, "Z2": 0.8}
    outputs = {}
    for mode in ("legacy", "memory", "speed"):
        model = make_incoherent_model(
            n, 633e-9, 10e-6, .001, .002, .003,
            method_zh=zh, method_z1=z1, method_z2=z2, bandlimit=bandlimit,
            tile_size=4, execution_mode=mode,
        ).to(device)
        a = amplitude.clone().requires_grad_()
        phi = phase.clone().requires_grad_()
        optimizer = torch.optim.Adam([a, phi], lr=.01, fused=device == "cuda")
        for step in range(2):
            optimizer.zero_grad(set_to_none=True)
            if mode == "memory":
                loss, prediction = incoherent_mse_backward(
                    model, a, phi, targets, waves, patches=patches, loss_scales=scales,
                )
            else:
                prediction = model(a, phi, waves.to(device), patches=patches)
                loss = sum(screen_mse_terms(value, targets[label], patches.get(label),
                                            scale=scales[label])[0]
                           for label, value in prediction.items())
                loss.backward()
            metrics = (*prediction.values(), loss, a.grad, phi.grad)
            projected_step(optimizer, a, phi)
            metrics += (a, phi)
            if mode == "legacy":
                outputs[step] = tuple(value.detach().clone() for value in metrics)
            else:
                for actual, expected in zip(metrics, outputs[step]):
                    torch.testing.assert_close(actual, expected, atol=3e-6, rtol=3e-5)


def test_wavefront_replay_preserves_rng_stream():
    streamed = torch.Generator().manual_seed(43)
    batched = torch.Generator().manual_seed(43)
    for _ in range(2):
        waves = RandomWavefrontReplay(5, 13, streamed)
        expected = random_wavefronts(5, 13, batched, "cpu")
        for _ in range(2):
            actual = torch.cat(list(waves.batches(1, "cpu")))
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(streamed.get_state(), batched.get_state(), rtol=0, atol=0)

@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable"))])
def test_tile_seed_replay_matches_materialized_wavefronts(device):
    size, tile, count = 8, 4, 3
    generator = torch.Generator().manual_seed(43)
    replay = RandomTiledWavefrontReplay(count, size, generator, tile_size=tile)
    memory = make_incoherent_model(size, 633e-9, 1e-5, .001, .002, .003,
        method_zh="shifted", method_z1="sampled_shifted", method_z2="sampled_shifted",
        tile_size=tile, execution_mode="memory").to(device)
    patches = {"Z1": (-1, 5), "Z2": (3, 2)}
    fields = []
    for (wave,) in replay.batches(1, device):
        field = torch.empty(size, size, dtype=torch.complex64, device=device)
        for window in memory.ph.windows:
            first, again = wave[window], wave[window]
            torch.testing.assert_close(first, again, rtol=0, atol=0)
            field[window].copy_(first)
        fields.append(field)
    materialized = torch.stack(fields)
    state = generator.get_state().clone()
    assert not torch.equal(materialized[0], materialized[1])
    torch.testing.assert_close(generator.get_state(), state)
    targets = {label: torch.ones(size, size, device=device) for label in patches}
    initial = torch.arange(size*size, device=device).reshape(size,size).float() / size
    results = []
    for source in (materialized, replay):
        amplitude = torch.full((size,size), .8, device=device, requires_grad=True)
        phase = initial.clone().requires_grad_()
        loss, intensity = incoherent_mse_backward(
            memory, amplitude, phase, targets, source, patches=patches)
        results.append((loss, *intensity.values(), amplitude.grad, phase.grad))
    for actual, expected in zip(*results):
        torch.testing.assert_close(actual, expected, rtol=2e-6, atol=1e-8)
    torch.testing.assert_close(generator.get_state(), state, rtol=0, atol=0)
