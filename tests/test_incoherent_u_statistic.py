import itertools

import pytest
import torch

from optics.incoherent_phase_estimators import (
    PhaseTileIntensityEstimator, independent_residual_product, residual_u_statistic,
)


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
