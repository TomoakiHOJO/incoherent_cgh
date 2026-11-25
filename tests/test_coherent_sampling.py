import itertools

import pytest
import torch

from optics.coherent_sampling import CoherentTileMaskEstimator, coherent_mask_moments, coherent_unbiased_mse


@pytest.mark.parametrize('b', [4, 5, 7])
def test_moment_formula_and_gradients_equal_distinct_index_enumeration(b):
    torch.manual_seed(210)
    z = torch.randn(b, 2, 2, dtype=torch.complex128, requires_grad=True)
    second, fourth = coherent_mask_moments(z)
    pair = sum((z[i]*z[j].conj()).real for i,j in itertools.permutations(range(b), 2))/(b*(b-1))
    quartic = sum((z[i]*z[j].conj()*z[k]*z[l].conj()).real
                  for i,j,k,l in itertools.permutations(range(b), 4))/(b*(b-1)*(b-2)*(b-3))
    torch.testing.assert_close(second, pair, atol=2e-13, rtol=2e-12)
    torch.testing.assert_close(fourth, quartic, atol=2e-13, rtol=2e-12)
    gradient, = torch.autograd.grad((second+fourth).sum(), z, retain_graph=True)
    expected, = torch.autograd.grad((pair+quartic).sum(), z)
    torch.testing.assert_close(gradient, expected, atol=2e-12, rtol=2e-11)


@pytest.mark.parametrize('k', [1, 2, 4])
def test_expectation_over_all_independent_masks_matches_full_loss_and_gradient(k):
    torch.manual_seed(720)
    contributions = torch.randn(4, 2, 2, dtype=torch.complex128, requires_grad=True)
    target = torch.rand(2, 2, dtype=torch.float64)
    subsets = list(itertools.combinations(range(4), k))
    estimates = torch.stack([contributions[list(s)].sum(0)*(4/k) for s in subsets])
    assignments = torch.tensor(list(itertools.product(range(len(subsets)), repeat=4)))
    fields = estimates[assignments].transpose(0, 1)
    expected_loss = coherent_unbiased_mse(fields, target.expand(len(assignments), -1, -1))
    full_loss = (contributions.sum(0).abs().square()-target).square().mean()
    torch.testing.assert_close(expected_loss, full_loss, atol=2e-12, rtol=2e-11)
    actual, = torch.autograd.grad(expected_loss, contributions, retain_graph=True)
    expected, = torch.autograd.grad(full_loss, contributions)
    torch.testing.assert_close(actual, expected, atol=2e-11, rtol=2e-10)


@pytest.mark.parametrize('method', ['asm', 'shifted'])
def test_shared_tile_fields_match_direct_masked_propagation_and_phase_scale_gradients(method):
    torch.manual_seed(920)
    model = CoherentTileMaskEstimator(8, 4, propagation=method, field_batch=2)
    phase = torch.rand(8, 8, requires_grad=True)
    scale = torch.tensor(.1, requires_grad=True)
    selected = [[0], [1], [2], [3], [1]]
    actual = model.field_estimates(phase, selected, scale)
    operator = model.shifted if method == 'shifted' else model.reference
    expected = torch.stack([operator(model.field(phase, scale)*model.tile_masks[row].any(0))*4 for row in selected])
    torch.testing.assert_close(actual, expected, atol=3e-6, rtol=3e-4)
    target = torch.rand(8, 8)
    left = torch.autograd.grad(coherent_unbiased_mse(actual, target), (phase, scale), retain_graph=True)
    right = torch.autograd.grad(coherent_unbiased_mse(expected, target), (phase, scale))
    for x,y in zip(left, right):torch.testing.assert_close(x, y, atol=3e-6, rtol=5e-4)
    reference = model.reference(model.field(phase, scale)).abs().square()
    torch.testing.assert_close(model.reference_intensity(phase, scale), reference, atol=0, rtol=0)


def test_constant_field_samples_reduce_to_deterministic_mse_and_gradcheck():
    torch.manual_seed(35)
    z = torch.randn(2, 2, dtype=torch.complex128, requires_grad=True)
    target = torch.rand(2, 2, dtype=torch.float64)
    loss = coherent_unbiased_mse(z.expand(50, -1, -1), target)
    torch.testing.assert_close(loss, (z.abs().square()-target).square().mean(), atol=2e-13, rtol=2e-12)
    samples = torch.randn(5, 2, 2, dtype=torch.complex128, requires_grad=True)
    assert torch.autograd.gradcheck(lambda value: coherent_unbiased_mse(value, target), (samples,))


def test_optical_phase_and_global_amplitude_gradients_are_unbiased_over_masks():
    torch.manual_seed(661)
    model = CoherentTileMaskEstimator(4, 2)
    phase = torch.rand(4, 4, dtype=torch.float64, requires_grad=True)
    scale = torch.tensor(.1, dtype=torch.float64, requires_grad=True)
    target = torch.rand(4, 4, dtype=torch.float64)
    subsets = list(itertools.combinations(range(4), 2))
    estimates = model.field_estimates(phase, subsets, scale)
    assignments = torch.tensor(list(itertools.product(range(len(subsets)), repeat=4)))
    stochastic = coherent_unbiased_mse(estimates[assignments].transpose(0, 1),
                                      target.expand(len(assignments), -1, -1))
    deterministic = (model.reference(model.field(phase, scale)).abs().square()-target).square().mean()
    torch.testing.assert_close(stochastic, deterministic, atol=2e-12, rtol=2e-11)
    gradients = torch.autograd.grad(stochastic, (phase, scale), retain_graph=True)
    full_gradients = torch.autograd.grad(deterministic, (phase, scale))
    for x,y in zip(gradients, full_gradients):
        torch.testing.assert_close(x, y, atol=2e-11, rtol=2e-10)


def test_negative_unbiased_loss_is_preserved_and_full_mask_ids_validated():
    values = torch.tensor([1, 1, 1, -1], dtype=torch.complex128)[:, None]
    torch.testing.assert_close(coherent_unbiased_mse(values, torch.zeros(1)), torch.tensor(-1., dtype=torch.float64))
    model = CoherentTileMaskEstimator(4, 2)
    with pytest.raises(ValueError):
        model.objective(torch.zeros(4, 4), torch.zeros(4, 4), [[0, 0, 1, 2]])


@pytest.mark.parametrize('loss_method', ['field_u4', 'corrected_u2', 'corrected_mse'])
def test_checkpoint_resume_replays_masks_adam_and_final_parameters(tmp_path, monkeypatch, loss_method):
    from types import SimpleNamespace
    import numpy as np
    from examples.study_coherent_phase_thinning import run_case
    torch.manual_seed(383)
    target = torch.rand(8, 8).numpy()
    phase = torch.rand(8, 8).numpy()
    args = SimpleNamespace(n=8, tile=2, z1=.05, wavelength=633e-9, pitch=1e-5,
        propagation='asm', mask_halfwidth=None, field_batch=16, fixed_amplitude=False,
        lr=.05, seed=42, mask_samples=1 if loss_method == 'corrected_mse' else 6,
        eval_every=1, checkpoint_every=1)
    cfg = dict(settings=dict(updates_by_k={'2': 5}))
    expected = tmp_path/'expected';actual = tmp_path/'actual'
    for folder in (expected, actual):
        folder.mkdir();np.save(folder/'target.npy', target);np.save(folder/'initial_phase.npy', phase)
    run_case(args, expected, cfg, torch.device('cpu'), 2, loss_method=loss_method)
    method = 'objective' if loss_method == 'field_u4' else 'corrected_intensity_estimates'
    original = getattr(CoherentTileMaskEstimator, method)
    calls = 0
    def stop_after_checkpoint(self, *a, **kw):
        nonlocal calls
        calls += 1
        if calls == 3:raise RuntimeError('test interruption')
        return original(self, *a, **kw)
    with monkeypatch.context() as patch:
        patch.setattr(CoherentTileMaskEstimator, method, stop_after_checkpoint)
        with pytest.raises(RuntimeError, match='test interruption'):
            run_case(args, actual, cfg, torch.device('cpu'), 2, loss_method=loss_method)
    run_case(args, actual, cfg, torch.device('cpu'), 2, loss_method=loss_method)
    for name in ('phase.npy', 'intensity.npy', 'input_amplitude.npy'):
        np.testing.assert_array_equal(np.load(expected/'k2'/name), np.load(actual/'k2'/name))
    left = torch.load(expected/'_checkpoints/k2.pt', weights_only=False)
    right = torch.load(actual/'_checkpoints/k2.pt', weights_only=False)
    np.testing.assert_array_equal(left['selections'], right['selections'])
    assert left['rng'] == right['rng']
    for key in left['optimizer']['state']:
        for name in ('step', 'exp_avg', 'exp_avg_sq'):
            torch.testing.assert_close(left['optimizer']['state'][key][name],
                                       right['optimizer']['state'][key][name], atol=0, rtol=0)
