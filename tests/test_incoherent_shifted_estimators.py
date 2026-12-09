from itertools import combinations, product

import pytest
import torch

from optics.incoherent_phase_estimators import residual_u_statistic
from optics.incoherent_two_plane_estimators import TwoPlaneTileIntensityEstimator
from optics.incoherent_shifted_estimators import ShiftedTwoPlaneTileIntensityEstimator
from optics.incoherent_tile_propagation import IncoherentTilePropagation


def reference_model(n=8, tile=4):
    model = TwoPlaneTileIntensityEstimator(n, tile, 633e-9, 1e-5, .03, .05)
    for name, distance in [('zh', .03), ('z1', .05)]:
        setattr(model, name, IncoherentTilePropagation(
            execution_mode='speed', transfer_phase_dtype=torch.float32,
            field_size=n, tile_size=tile, wavelength=633e-9, pitch=1e-5,
            z=distance, pad_factor=2, bandlimit=True, mask_type='soft',
            mask_delta_pixels=tile/4, boundary_weight=.5, nyquist_average=True))
    return model


@pytest.mark.parametrize('plane', ['amplitude', 'phase', 'both'])
@pytest.mark.parametrize('checkpointed', [False, True])
def test_shifted_u_estimates_loss_gradients_match_existing_pairwise(plane, checkpointed):
    torch.manual_seed(681)
    fast = ShiftedTwoPlaneTileIntensityEstimator(8, 4, 633e-9, 1e-5, .03, .05, fft_batch=3)
    reference = reference_model()
    amplitude = (.5 + torch.rand(8, 8)).requires_grad_()
    phase = torch.rand(8, 8, requires_grad=True)
    waves = torch.exp(2j * torch.pi * torch.rand(3, 8, 8))
    target = torch.rand(8, 8)
    ids = dict(amplitude_ids=[[0, 1], [1, 3], [0, 2]] if plane != 'phase' else None,
               phase_ids=[[1, 2], [0, 3], [1, 3]] if plane != 'amplitude' else None,
               amplitude_batch=2)
    expected = reference.estimates(amplitude, phase, waves, **ids)
    actual = (fast.estimates_checkpointed(amplitude, phase, waves, wave_batch=2, **ids)
              if checkpointed else fast.estimates(amplitude, phase, waves, **ids))
    loss_expected = residual_u_statistic(expected, target)
    loss_actual = residual_u_statistic(actual, target)
    expected_gradients = torch.autograd.grad(loss_expected, (amplitude, phase))
    actual_gradients = torch.autograd.grad(loss_actual, (amplitude, phase))
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=3e-4)
    torch.testing.assert_close(loss_actual, loss_expected, atol=2e-6, rtol=3e-4)
    for actual_gradient, expected_gradient in zip(actual_gradients, expected_gradients):
        torch.testing.assert_close(actual_gradient, expected_gradient, atol=2e-6, rtol=5e-4)


def test_shifted_training_evaluation_always_uses_full_asm_and_independent_counts():
    torch.manual_seed(991)
    shifted = ShiftedTwoPlaneTileIntensityEstimator(8, 4, 633e-9, 1e-5, .03, .05)
    full = TwoPlaneTileIntensityEstimator(8, 4, 633e-9, 1e-5, .03, .05)
    amplitude = torch.rand(8, 8)
    phase = torch.rand(8, 8)
    waves = torch.exp(2j * torch.pi * torch.rand(3, 8, 8))
    training = shifted.estimates(amplitude, phase, waves).mean(0)
    reference = full.full_intensity(amplitude, phase, waves)
    actual = shifted.full_intensity(amplitude, phase, waves)
    assert torch.equal(actual, reference)
    assert not torch.allclose(training, reference, atol=1e-5, rtol=1e-4)
    assert shifted.counts['training']['zh_forward'] == 3
    assert shifted.counts['evaluation']['zh_forward'] == 3
    assert shifted._scope == 'training'


@pytest.mark.parametrize('thin_phase', [False, True])
def test_amplitude_ensemble_correction_matches_all_tiles_in_mean(thin_phase):
    generator = torch.Generator().manual_seed(658)
    model = ShiftedTwoPlaneTileIntensityEstimator(8, 4, 633e-9, 1e-5, .03, .05,
                                                  amplitude_incoherent=True)
    amplitude = torch.rand(8, 8, generator=generator).requires_grad_()
    phase = torch.rand(8, 8, generator=generator).requires_grad_()
    incident = torch.exp(2j * torch.pi * torch.rand(8, 8, generator=generator))
    # Orthogonal sign columns cancel inter-amplitude terms exactly in this average.
    signs = torch.tensor([[1, 1, 1, 1], [1, 1, -1, -1], [1, -1, 1, -1], [1, -1, -1, 1]])
    waves = incident * signs.reshape(4, 2, 2).repeat_interleave(4, 1).repeat_interleave(4, 2)
    masks = tuple(combinations(range(4), 2))
    samples = list(product(range(len(waves)), masks, masks if thin_phase else (None,)))
    wave_ids, amplitude_ids, phase_ids = zip(*samples)
    corrected = model.estimates_checkpointed(amplitude, phase, waves[list(wave_ids)],
        amplitude_ids=amplitude_ids, phase_ids=phase_ids if thin_phase else None, wave_batch=12).mean(0)
    full = model.estimates(amplitude, phase, waves).mean(0)
    torch.testing.assert_close(corrected, full, rtol=3e-4, atol=2e-6)
    target = torch.rand(8, 8, generator=generator)
    expected = torch.autograd.grad((full-target).square().mean(), (amplitude, phase))
    actual = torch.autograd.grad((corrected-target).square().mean(), (amplitude, phase))
    for left, right in zip(actual, expected):
        torch.testing.assert_close(left, right, rtol=5e-4, atol=2e-6)


def test_shifted_cache_rebuilt_after_model_move_and_invalid_options_rejected():
    model = ShiftedTwoPlaneTileIntensityEstimator(8, 4, 633e-9, 1e-5, .03, .05)
    value = torch.randn(3, 8, 8, dtype=torch.complex64)
    first = model._propagate('zh', value)
    assert len(model._shifted_cache) == 1
    model.to('cpu')
    assert not model._shifted_cache
    torch.testing.assert_close(model._propagate('zh', value), first, atol=0, rtol=0)
    with pytest.raises(ValueError):
        ShiftedTwoPlaneTileIntensityEstimator(8, 4, 633e-9, 1e-5, .03, .05, pad_factor=4)
    with pytest.raises(ValueError):
        ShiftedTwoPlaneTileIntensityEstimator(8, 4, 633e-9, 1e-5, .03, .05, fft_batch=0)


def test_k8_two_plane_adam_matches_pairwise_reference_multiple_updates():
    torch.manual_seed(521)
    shifted = ShiftedTwoPlaneTileIntensityEstimator(8, 2, 633e-9, 1e-5, .03, .05, fft_batch=5)
    reference = reference_model(8, 2)
    a = (.5 + torch.rand(8, 8)).requires_grad_()
    p = torch.rand(8, 8, requires_grad=True)
    ar = a.detach().clone().requires_grad_()
    pr = p.detach().clone().requires_grad_()
    opt = torch.optim.Adam([a, p], lr=.05)
    opt_reference = torch.optim.Adam([ar, pr], lr=.05)
    target = torch.rand(8, 8)
    for _ in range(3):
        waves = torch.exp(2j * torch.pi * torch.rand(2, 8, 8))
        ids = dict(amplitude_ids=[torch.randperm(16)[:8].tolist() for _ in range(2)],
                   phase_ids=[torch.randperm(16)[:8].tolist() for _ in range(2)])
        opt.zero_grad();opt_reference.zero_grad()
        y = shifted.estimates_checkpointed(a, p, waves, wave_batch=1, amplitude_batch=3, **ids)
        yr = reference.estimates(ar, pr, waves, **ids)
        loss = residual_u_statistic(y, target)
        loss_reference = residual_u_statistic(yr, target)
        loss.backward();loss_reference.backward()
        torch.testing.assert_close(y, yr, atol=2e-6, rtol=5e-4)
        torch.testing.assert_close(a.grad, ar.grad, atol=2e-6, rtol=5e-4)
        torch.testing.assert_close(p.grad, pr.grad, atol=2e-6, rtol=5e-4)
        opt.step();opt_reference.step()
        torch.testing.assert_close(a, ar, atol=2e-5, rtol=5e-4)
        torch.testing.assert_close(p, pr, atol=2e-5, rtol=5e-4)
        for left, right in ((a, ar), (p, pr)):
            for name in ('exp_avg', 'exp_avg_sq'):
                torch.testing.assert_close(opt.state[left][name], opt_reference.state[right][name],
                                           atol=2e-6, rtol=5e-4)
