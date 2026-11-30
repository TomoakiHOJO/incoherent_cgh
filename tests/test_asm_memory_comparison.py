"""Policy-level correctness tests against ordinary PyTorch FFT autograd."""
from dataclasses import replace
from itertools import product

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from optics.asm_memory_comparison import ComparisonConfig, MatchedIncoherentComparison
from optics.cgh_comparison_state import ComparisonState, NAMES
from optics.region_wavefront_replay import RegionWavefrontReplay
from optics.tile_support import supported_inputs, support_radius
from optics.tile_support import window_at

DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable"))]


def materialize_wave(wave, size, tile, device):
    result = torch.empty(size, size, dtype=torch.complex64, device=device)
    for origin in product(range(0, size, tile), repeat=2):
        window = window_at(origin, tile)
        result[window] = wave[window]
    return result


def standard_linear(value, transfer):
    offset = (transfer.shape[0] - value.shape[0]) // 2
    padded = F.pad(value, (offset, offset, offset, offset))
    output = torch.fft.ifft2(torch.fft.fft2(padded) * transfer.detach())
    return output[offset:offset+value.shape[0], offset:offset+value.shape[1]]


def standard_shifted(value, stage, output_origin):
    result = torch.zeros(stage.tile_size, stage.tile_size, device=value.device,
                         dtype=torch.complex64)
    for origin, window in zip(stage.origins, stage.windows):
        transfer = stage._transfer((output_origin[0]-origin[0], output_origin[1]-origin[1]), value)
        result = result + standard_linear(value[window], transfer)
    return result


def reference_intensity(model, amplitude, phase, source, origin):
    """No custom autograd Function or manual adjoint is used by this reference."""
    c = model.config
    result = 0
    for (wave,) in source.batches(1, amplitude.device):
        dense = materialize_wave(wave, c.size, source.region_size, amplitude.device) * amplitude
        if model.stream is None:
            phase_input = standard_linear(dense, model.stages[0].otf)
        else:
            rows = []
            for x in range(0, c.size, c.tile):
                rows.append(torch.cat([standard_shifted(dense, model.stages[0], (x, y))
                                       for y in range(0, c.size, c.tile)], dim=1))
            phase_input = torch.cat(rows, dim=0)
        modulated = phase_input * torch.exp(1j * phase)
        if model.stream is None:
            output = standard_linear(modulated, model.stages[1].otf)
            if origin is not None:
                output = output[window_at(origin, c.tile)]
        elif origin is not None:
            output = standard_shifted(modulated, model.stages[1], origin)
        else:
            output = torch.cat([torch.cat([
                standard_shifted(modulated, model.stages[1], (x, y))
                for y in range(0, c.size, c.tile)], dim=1)
                for x in range(0, c.size, c.tile)], dim=0)
        result = result + output.abs().square() / len(source)
    return result


@pytest.mark.parametrize("device", DEVICES)
def test_wavefront_regions_are_independent_of_access_order_and_propagation_tile(device):
    source = RegionWavefrontReplay(3, 16, torch.Generator().manual_seed(43), region_size=4)
    for (wave,) in source.batches(1, device):
        a = materialize_wave(wave, 16, 4, device)
        b = materialize_wave(wave, 16, 8, device)
        torch.testing.assert_close(a, b, rtol=0, atol=0)
        torch.testing.assert_close(a, materialize_wave(wave, 16, 2, device), rtol=0, atol=0)
        torch.testing.assert_close(a, wave[(slice(0, 16), slice(0, 16))], rtol=0, atol=0)
        reverse = torch.empty_like(a)
        for origin in reversed(tuple(product(range(0, 16, 8), repeat=2))):
            window = window_at(origin, 8)
            reverse[window] = wave[window]
        torch.testing.assert_close(a, reverse, rtol=0, atol=0)
        torch.testing.assert_close(wave[(slice(3, 11), slice(2, 13))], a[3:11, 2:13], rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("method", ("asm_gpu", "shifted_gpu", "shifted_ssd"))
@pytest.mark.parametrize("origin", ((8, 0), None))
@pytest.mark.parametrize("zero_phase", (False, True))
def test_manual_gradients_and_adam_match_own_fft_autograd(tmp_path, device, method, origin, zero_phase):
    c = ComparisonConfig(16, 8, wavefronts=3, zh=.003, z1=.005, mask_delta_pixels=1)
    model = MatchedIncoherentComparison(c, method, device,
                                      directory=tmp_path if method == "shifted_ssd" else None)
    target = torch.rand(16, 16, generator=torch.Generator().manual_seed(11)).numpy()
    model.state.initialize(target)
    if zero_phase:
        for window in model.windows:
            model.state.write("phase", window, torch.zeros_like(model.state.read("phase", window)))
    full = (slice(None), slice(None))
    params = [model.state.read(name, full).clone().requires_grad_() for name in ("amplitude", "phase")]
    adam = torch.optim.Adam(params, lr=c.rate)
    rng = torch.Generator().manual_seed(c.noise_seed)
    pointers = [id(model.state.arrays[name]) for name in NAMES]
    model.prepare()
    caches = {name: (value.clone(), value.data_ptr()) for name, value in model.resident_tensors().items()
              if not name.startswith("common.")}
    for _ in range(2):
        source = model.source(rng)
        assert source.region_size == (c.size if method == "asm_gpu" else c.tile)
        expected = reference_intensity(model, *params, source, origin)
        reference_target = torch.as_tensor(target, device=device)
        if origin is not None:
            reference_target = reference_target[window_at(origin, c.tile)]
        expected_loss = (expected - reference_target).square().mean()
        adam.zero_grad(set_to_none=True)
        expected_loss.backward()
        loss, residual = model.forward(source, origin)
        if residual is not None:
            actual_mean = residual / (2 / expected.numel()) + reference_target
            torch.testing.assert_close(actual_mean, expected, atol=3e-6, rtol=3e-5)
        saved_moments = {name: model.state.read(name, full).clone() for name in NAMES[5:]}
        model.backward(source, origin, residual)
        for name, before in saved_moments.items():
            torch.testing.assert_close(model.state.read(name, full), before, rtol=0, atol=0)
        torch.testing.assert_close(loss, expected_loss, atol=3e-6, rtol=3e-5)
        for name, parameter in zip(("grad_a", "grad_theta"), params):
            torch.testing.assert_close(model.state.read(name, full), parameter.grad, atol=3e-7, rtol=3e-5)
        model.state.update_moments()
        # Parameters must still equal their values before all moments complete.
        for name, parameter in zip(("amplitude", "phase"), params):
            torch.testing.assert_close(model.state.read(name, full), parameter, atol=3e-6, rtol=3e-5)
        model.state.update_parameters()
        adam.step()
        with torch.no_grad():
            params[0].clamp_(0, c.amplitude_max)
            params[1].remainder_(2 * torch.pi)
        for index, (name, suffix) in enumerate((("amplitude", "a"), ("phase", "theta"))):
            torch.testing.assert_close(model.state.read(name, full), params[index], atol=4e-6, rtol=5e-5)
            for prefix, key in (("m_", "exp_avg"), ("v_", "exp_avg_sq")):
                torch.testing.assert_close(model.state.read(prefix+suffix, full), adam.state[params[index]][key],
                                           atol=3e-8, rtol=5e-5)
        assert [id(model.state.arrays[name]) for name in NAMES] == pointers
        for name, (value, pointer) in caches.items():
            current = model.resident_tensors()[name]
            assert current.data_ptr() == pointer
            torch.testing.assert_close(current, value, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("paired", (False, True))
def test_shifted_storage_and_pruning_match_multistep(tmp_path, device, paired):
    c = ComparisonConfig(32, 8, wavefronts=2, zh=.00001, z1=.00002,
                         mask_delta_pixels=1, paired=paired)
    models = [MatchedIncoherentComparison(replace(c, skip_zero=skip), method, device,
              directory=tmp_path / f"{method}_{skip}" if method == "shifted_ssd" else None)
              for method, skip in (("shifted_gpu", False), ("shifted_gpu", True), ("shifted_ssd", True))]
    target = np.ones((32, 32), dtype=np.float32) * .5
    for model in models:
        model.state.initialize(target)
        # Nonzero past moments even on tiles with zero current optical gradient.
        for name in NAMES[5:]:
            for window in model.windows:
                model.state.write(name, window, torch.full((8, 8), .001, device=device))
        model.prepare()
    full = (slice(None), slice(None))
    rng = torch.Generator().manual_seed(43)
    for origin in ((0, 0), (24, 24), (8, 16)):
        source = models[0].source(rng)
        reference_values = None
        # Complex wave equality is checked independently of intensity/loss.
        for (wave,) in source.batches(1, device):
            fields = [model.stream._output_field(model.state.amplitude, model.state.phase,
                      wave, model.stages[1], origin) for model in models]
            for field in fields[1:]:
                torch.testing.assert_close(field, fields[0], atol=3e-6, rtol=5e-5)
            del fields, wave
        for model in models:
            loss, residual = model.forward(source, origin)
            model.backward(source, origin, residual)
            gradients = [model.state.read(name, full).clone() for name in ("grad_a", "grad_theta")]
            model.state.update_moments()
            model.state.update_parameters()
            values = [loss, residual, *gradients, *(model.state.read(name, full).clone() for name in NAMES)]
            if reference_values is None:
                reference_values = values
            else:
                for actual, expected in zip(values, reference_values):
                    torch.testing.assert_close(actual, expected, atol=3e-6, rtol=5e-5)
        stats = models[-1].skip_statistics(origin)
        assert stats["Zh"]["skipped"] > 0 and stats["Z1"]["skipped"] > 0
    assert set(models[-1].state.arrays) == set(NAMES)
    assert all(isinstance(p, np.memmap) for p in models[-1].state.arrays.values())
    assert len(list((tmp_path / "shifted_ssd_True").glob("*.npy"))) == 9


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("method", ("asm_gpu", "shifted_gpu"))
def test_resident_paths_do_not_offload_and_keep_nine_arrays(device, method, monkeypatch):
    c = ComparisonConfig(16, 8, wavefronts=2)
    model = MatchedIncoherentComparison(c, method, device)
    model.state.initialize(np.ones((16, 16), dtype=np.float32))
    model.prepare()
    assert sum(p.numel()*p.element_size() for p in model.state.arrays.values()) == 9*16*16*4
    assert len({p.untyped_storage().data_ptr() for p in model.state.arrays.values()}) == 9
    assert all(not p.requires_grad and p.grad is None for p in model.state.arrays.values())
    source = model.source(torch.Generator().manual_seed(43))

    def forbid_cpu(*args, **kwargs):
        raise AssertionError("Resident optical execution must not offload tensors")

    with monkeypatch.context() as context:
        context.setattr(torch.Tensor, "cpu", forbid_cpu)
        loss, residual = model.forward(source, (0, 0))
        assert not model.state.arrays["grad_a"].count_nonzero()
        assert not model.state.arrays["grad_theta"].count_nonzero()
        model.backward(source, (0, 0), residual)
        model.state.update_moments()
        model.state.update_parameters()


def test_state_barriers_and_zero_gradient_moment_decay(tmp_path):
    state = ComparisonState(16, 8, "cpu", directory=tmp_path)
    state.initialize(np.ones((16, 16), dtype=np.float32))
    with pytest.raises(RuntimeError):
        state.update_moments()
    state.begin_gradients()
    with pytest.raises(RuntimeError):
        state.update_parameters()
    for name in NAMES[5:]:
        state.arrays[name][:] = .1
    state.finish_gradients()
    before = state.arrays["amplitude"].copy()
    state.update_moments()
    np.testing.assert_allclose(state.arrays["m_a"], .09, atol=1e-8)
    np.testing.assert_allclose(state.arrays["v_a"], .0999, atol=1e-8)
    np.testing.assert_array_equal(state.arrays["amplitude"], before)
    state.update_parameters()
    assert np.all(state.arrays["amplitude"] < before)


@pytest.mark.parametrize("nyquist", (False, True))
@pytest.mark.parametrize("distance", (.00001, .0001))
def test_support_bound_including_nyquist_and_both_distances(nyquist, distance):
    c = ComparisonConfig(48, 8, wavefronts=1, zh=distance, z1=distance*2,
                         nyquist_average=nyquist, mask_delta_pixels=1)
    model = MatchedIncoherentComparison(c, "shifted_gpu", "cpu")
    value = torch.ones(8, 8, dtype=torch.complex64)
    for stage in model.stages:
        for origin in ((0, 0), (16, 24), (40, 40)):
            selected = {pair for pair, _ in supported_inputs(stage, origin)}
            for pair in set(stage.origins) - selected:
                transfer = stage._transfer((origin[0]-pair[0], origin[1]-pair[1]), value)
                assert transfer.count_nonzero() == 0
        stage.mask_type = "hard"
        assert support_radius(stage) is None
        assert len(list(supported_inputs(stage, (0, 0)))) == len(stage.origins)
        stage.mask_type = "soft"
        stage.wavelength = stage.pitch * 2
        assert support_radius(stage) is None


def test_invalid_observation_and_existing_ssd_files_are_protected(tmp_path):
    c = ComparisonConfig(16, 8)
    model = MatchedIncoherentComparison(c, "shifted_ssd", "cpu", directory=tmp_path)
    with pytest.raises(FileExistsError):
        MatchedIncoherentComparison(c, "shifted_ssd", "cpu", directory=tmp_path)
    with pytest.raises(ValueError):
        model.forward(model.source(torch.Generator().manual_seed(43)), (1, 0))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("method,paired", (("asm_gpu", False), ("shifted_gpu", False),
    ("shifted_ssd", False), ("shifted_gpu", True), ("shifted_ssd", True)))
@pytest.mark.parametrize("origin", ((4, 0), None))
def test_production_iteration_never_calls_autograd(tmp_path, monkeypatch, device, method, paired, origin):
    c = ComparisonConfig(8, 4, wavefronts=2, paired=paired, mask_delta_pixels=1)
    model = MatchedIncoherentComparison(c, method, device,
              directory=tmp_path if method == "shifted_ssd" else None)
    model.state.initialize(np.full((8, 8), .5, dtype=np.float32))
    rng = torch.Generator().manual_seed(43)

    def forbidden(*args, **kwargs):
        raise AssertionError("The production comparison must not enter any autograd API")

    with monkeypatch.context() as context:
        context.setattr(torch.autograd.Function, "apply", classmethod(forbidden))
        context.setattr(torch.autograd, "backward", forbidden)
        context.setattr(torch.autograd, "grad", forbidden)
        context.setattr(torch.Tensor, "backward", forbidden)
        model.prepare()
        for _ in range(2):
            source = model.source(rng)
            loss, residual = model.forward(source, origin)
            model.backward(source, origin, residual)
            model.state.update_moments()
            model.state.update_parameters()
            assert not loss.requires_grad and loss.grad_fn is None
            if residual is not None:
                assert not residual.requires_grad and residual.grad_fn is None
            assert all(not value.requires_grad and value.grad_fn is None
                       for value in model.resident_tensors().values())
        assert model.state.iteration == 2


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("coherent", (False, True))
def test_full_asm_processing_and_updates_are_independent_of_observation_tile(device, coherent, monkeypatch):
    """Changing T must not partition dense physics, gradient sums, or Adam.

    Full observation holds the objective fixed while T varies. Existing tests
    independently verify the retained patch objective against FFT autograd.
    """
    from optics.coherent_memory_comparison import MatchedCoherentComparison
    from optics.incoherent import _TiledWavefront
    import optics.cgh_comparison_state as state_module

    factory = MatchedCoherentComparison if coherent else MatchedIncoherentComparison
    models = [factory(ComparisonConfig(16, t, wavefronts=2), "asm_gpu", device)
              for t in (2, 4, 8)]
    for model in models:
        model.state.initialize(np.full((16, 16), .5, dtype=np.float32))
        model.prepare()
        assert model.state.tile == 16
        assert len(model.state.windows) == 1
    counts = []
    generate = _TiledWavefront.__getitem__
    calls = 0

    def counted_generation(self, window):
        nonlocal calls
        calls += 1
        wave = generate(self, window)
        assert wave.shape == (16, 16)
        return wave

    def full_only(function):
        def checked(*args, **kwargs):
            assert args[0].shape in (torch.Size((16, 16)), torch.Size(()))
            return function(*args, **kwargs)
        return checked

    monkeypatch.setattr(_TiledWavefront, "__getitem__", counted_generation)
    monkeypatch.setattr(state_module, "update_adam_moments", full_only(state_module.update_adam_moments))
    monkeypatch.setattr(state_module, "apply_adam_tile", full_only(state_module.apply_adam_tile))
    generators = [torch.Generator().manual_seed(43) for _ in models]
    for _ in range(3):
        expected = None
        for model, rng in zip(models, generators):
            before = calls
            source = model.source(rng)
            loss, residual = model.forward(source, None)
            model.backward(source, None, residual)
            model.state.update_moments()
            model.state.update_parameters()
            counts.append(calls-before)
            values = [loss, residual, *(value.clone() for value in model.state.arrays.values())]
            if expected is None:
                expected = values
            else:
                for actual, wanted in zip(values, expected):
                    torch.testing.assert_close(actual, wanted, rtol=0, atol=0)
    assert counts == [0 if coherent else 3*2]*9
