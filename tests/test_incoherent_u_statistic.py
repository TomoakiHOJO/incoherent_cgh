import itertools

import pytest
import torch

from optics.incoherent_phase_estimators import (
    PhaseTileIntensityEstimator,
    independent_residual_product,
    residual_shared_mask_u_statistic,
    residual_u_statistic,
)
from optics.incoherent_sampling_moments import unbiased_subset_intensity


@pytest.mark.parametrize('b', [2, 3, 7])
def test_u_sum_formula_matches_all_ordered_pairs_and_gradients(b):
    g = torch.Generator().manual_seed(38)
    x = torch.randn(b, 3, 4, generator=g, dtype=torch.float64, requires_grad=True)
    target = torch.rand(3, 4, generator=g, dtype=torch.float64)
    fast = residual_u_statistic(x, target)
    direct = torch.stack([independent_residual_product(x[i], x[j], target)
                          for i in range(b) for j in range(b) if i != j]).mean()
    torch.testing.assert_close(fast, direct, atol=2e-15, rtol=2e-14)
    gf, = torch.autograd.grad(fast, x, retain_graph=True)
    gd, = torch.autograd.grad(direct, x)
    torch.testing.assert_close(gf, gd, atol=2e-15, rtol=2e-14)


def test_b2_matches_product_with_float32_inputs():
    torch.manual_seed(79)
    x = torch.randn(2, 3, 4, requires_grad=True); target = torch.rand(3, 4)
    u = residual_u_statistic(x, target)
    product = independent_residual_product(x[0], x[1], target)
    gu, = torch.autograd.grad(u, x, retain_graph=True)
    gp, = torch.autograd.grad(product, x)
    torch.testing.assert_close(u.float(), product, atol=1e-7, rtol=2e-6)
    torch.testing.assert_close(gu, gp, atol=2e-8, rtol=2e-6)


def test_independent_mask_batch_matches_existing_per_wave_optical_path():
    g = torch.Generator().manual_seed(251)
    model = PhaseTileIntensityEstimator(4, 2, 633e-9, 1e-5, .03, .05)
    a = torch.rand(4, 4, generator=g, dtype=torch.float64).requires_grad_()
    p = torch.rand(4, 4, generator=g, dtype=torch.float64).requires_grad_()
    w = torch.exp(2j*torch.pi*torch.rand(5, 4, 4, generator=g, dtype=torch.float64))
    ids = [[0, 1], [1, 2], [0, 1], [2, 3], [1, 3]]
    target = torch.rand(4, 4, generator=g, dtype=torch.float64)
    batch = model.estimates_independent_masks(a, p, w, ids)
    loop = torch.stack([model.estimate(a, p, w[i:i+1], row) for i, row in enumerate(ids)])
    torch.testing.assert_close(batch, loop, atol=1e-14, rtol=2e-12)
    gb = torch.autograd.grad(residual_u_statistic(batch, target), (a, p), retain_graph=True)
    gl = torch.autograd.grad(residual_u_statistic(loop, target), (a, p))
    for x, y in zip(gb, gl):torch.testing.assert_close(x, y, atol=1e-13, rtol=2e-11)
    b2 = residual_u_statistic(batch[:2], target)
    old = independent_residual_product(batch[0], batch[1], target)
    g2 = torch.autograd.grad(b2, (a, p), retain_graph=True)
    go = torch.autograd.grad(old, (a, p))
    torch.testing.assert_close(b2, old, atol=1e-14, rtol=2e-12)
    for x, y in zip(g2, go):torch.testing.assert_close(x, y, atol=1e-13, rtol=2e-11)


def test_u_expectation_over_independent_draws_is_squared_ensemble_residual():
    torch.manual_seed(25)
    pool = torch.randn(3, 2, 2, dtype=torch.float64, requires_grad=True)
    target = torch.rand(2, 2, dtype=torch.float64)
    average = torch.stack([residual_u_statistic(pool[list(ids)], target)
                           for ids in itertools.product(range(3), repeat=3)]).mean()
    reference = (pool.mean(0)-target).square().mean()
    torch.testing.assert_close(average, reference)
    ga, = torch.autograd.grad(average, pool, retain_graph=True)
    gr, = torch.autograd.grad(reference, pool)
    torch.testing.assert_close(ga, gr)


def test_invalid_sample_counts_and_negative_loss():
    with pytest.raises(ValueError):residual_u_statistic(torch.ones(1, 2, 2), torch.zeros(2, 2))
    with pytest.raises(ValueError):residual_u_statistic(torch.ones(3, 2, 2), torch.zeros(2))
    x = torch.tensor([[[-1.]], [[1.]]], requires_grad=True)
    loss = residual_u_statistic(x, torch.zeros(1, 1))
    assert loss.item() == -1
    assert torch.autograd.grad(loss, x)[0].abs().sum() > 0


@pytest.mark.parametrize("half", [1, 2, 5, 20])
def test_shared_mask_u_matches_all_pairs_plus_same_mask_pairs_and_gradients(half):
    b = 2 * half
    g = torch.Generator().manual_seed(100 + half)
    x = torch.randn(b, 3, 4, generator=g, dtype=torch.float64, requires_grad=True)
    target = torch.rand(3, 4, generator=g, dtype=torch.float64)
    fast = residual_shared_mask_u_statistic(x, target)

    all_pairs = [
        independent_residual_product(x[i], x[j], target)
        for i in range(b) for j in range(i + 1, b)
    ]
    same_mask_pairs = [
        independent_residual_product(x[a], x[a + half], target)
        for a in range(half)
    ]
    assert len(all_pairs) == b * (b - 1) // 2
    assert len(same_mask_pairs) == half
    assert len(all_pairs) + len(same_mask_pairs) == 2 * half * half
    direct = (torch.stack(all_pairs).sum() + torch.stack(same_mask_pairs).sum()) / (2 * half * half)

    torch.testing.assert_close(fast, direct, atol=2e-15, rtol=2e-14)
    gf, = torch.autograd.grad(fast, x, retain_graph=True)
    gd, = torch.autograd.grad(direct, x)
    torch.testing.assert_close(gf, gd, atol=2e-15, rtol=2e-14)


def test_shared_mask_u_unbiased_for_balanced_affine_masks_and_gradients():
    from example_inc.study_phase_tile_proposals import AFFINE_BLOCKS, RETAINED, TILES

    g = torch.Generator().manual_seed(314)
    # 3 incident wavefronts in a finite pool, 16 complex tile fields per wave on a 2x2 screen.
    real = torch.randn(3, TILES, 2, 2, generator=g, dtype=torch.float64, requires_grad=True)
    imag = torch.randn(3, TILES, 2, 2, generator=g, dtype=torch.float64, requires_grad=True)
    fields = torch.complex(real, imag)
    target = torch.rand(2, 2, generator=g, dtype=torch.float64)

    # Exact full-tile mean intensity over the wavefront pool.
    full_mean = fields.sum(dim=1).abs().square().mean(dim=0)
    exact_mse = (full_mean - target).square().mean()

    # Conditional mean intensity estimate for each of the 20 affine-plane masks.
    block_means = []
    for block in AFFINE_BLOCKS:
        subset = fields[:, list(block)]
        intensity = subset.sum(dim=1).abs().square()
        diagonal = subset.abs().square().sum(dim=1)
        est = unbiased_subset_intensity(intensity, diagonal, TILES, RETAINED)
        block_means.append(est.mean(dim=0))
    mu_20 = torch.stack(block_means, dim=0)
    # Because all 40 wavefronts are independent and the loss has no self-wavefront (i == j) terms,
    # evaluating on [mu_20, mu_20] equals the exact expectation E_u[L_shared | S].
    expected_shared_u = residual_shared_mask_u_statistic(torch.cat([mu_20, mu_20], dim=0), target)

    torch.testing.assert_close(expected_shared_u, exact_mse, atol=1e-13, rtol=1e-13)
    g_shared = torch.autograd.grad(expected_shared_u, (real, imag), retain_graph=True)
    g_exact = torch.autograd.grad(exact_mse, (real, imag))
    for gs, ge in zip(g_shared, g_exact):
        torch.testing.assert_close(gs, ge, atol=1e-13, rtol=1e-13)


def test_shared_mask_u_invalid_inputs():
    with pytest.raises(ValueError):
        residual_shared_mask_u_statistic(torch.ones(1, 2, 2), torch.zeros(2, 2))
    with pytest.raises(ValueError):
        residual_shared_mask_u_statistic(torch.ones(3, 2, 2), torch.zeros(2, 2))
    with pytest.raises(ValueError):
        residual_shared_mask_u_statistic(torch.ones(4, 2, 2), torch.zeros(2))


def test_shared_mask_u_shifted_objective_matches_direct():
    from example_inc.study_shifted_thinning import model_for, objective
    from optics.incoherent import random_wavefronts_on_device
    from optics.phase_utils import make_initial_phase

    n, m = 16, 4
    device = torch.device("cpu")
    rng = torch.Generator(device=device).manual_seed(77)
    target = torch.rand((n, n), generator=rng, device=device)
    waves = random_wavefronts_on_device(m, n, rng, device)
    estimator = model_for(device, 2, n, n // 4)
    shared = [[0, 1, 2, 3], [4, 5, 6, 7]]
    ids = (None, shared + shared)

    a = torch.ones_like(target).requires_grad_()
    p = make_initial_phase(n, device, "random", seed=42).requires_grad_()
    samples = estimator.estimates(a, p, waves, amplitude_ids=ids[0], phase_ids=ids[1], amplitude_batch=2)
    r = samples.double() - target
    all_pairs = sum((r[i] * r[j]).mean() for i in range(m) for j in range(i + 1, m))
    same_pairs = sum((r[k] * r[k + m // 2]).mean() for k in range(m // 2))
    expected = (all_pairs + same_pairs) / (2 * (m // 2) ** 2)
    g_exp = torch.autograd.grad(expected, (a, p))

    actual = objective(estimator, a, p, waves, target, ids, "shared_u", amplitude_batch=2, wave_batch=1)
    g_act = torch.autograd.grad(actual, (a, p))
    torch.testing.assert_close(actual, expected, rtol=2e-3, atol=1e-6, check_dtype=False)
    for ga, ge in zip(g_act, g_exp):
        torch.testing.assert_close(ga, ge, rtol=2e-3, atol=1e-6, check_dtype=False)
