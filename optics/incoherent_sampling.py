"""Sampling and evaluation helpers for incoherent mask estimators."""

import torch

from optics.incoherent import projected_step, screen_mse_terms
from optics.incoherent_phase_estimators import residual_u_statistic


@torch.no_grad()
def evaluate_estimator(model, a, p, evaluation, target, *, batch_size=30):
    image=torch.zeros_like(target)
    with model.count_scope('evaluation'):
        for batch in evaluation.split(batch_size):
            image.add_(model.full_intensity(a,p,batch),alpha=len(batch)/len(evaluation))
    return image,float((image-target).square().mean())


def draw_mask(rng, k, *, tile_count=16, drawn_count=8):
    # Match the historical uniform prefix-of-eight stream for k <= 8.
    drawn=rng.sample(range(tile_count), drawn_count)
    return list(range(tile_count)) if k == tile_count else drawn[:k]


def tile_selection_mask(ids, axis, tile_size, device):
    """Expand a row-major tile selection to one spatial Boolean mask."""
    coarse = torch.tensor([index in ids for index in range(axis**2)], device=device)
    return coarse.reshape(axis, axis).repeat_interleave(tile_size, 0).repeat_interleave(tile_size, 1)


def masked_asm_step(model, optimizer, amplitude, phase, incident, target, *, plane, mask, gain):
    """Do one mean-intensity MSE update with one optional masked hologram."""
    optimizer.zero_grad(set_to_none=True)
    prediction = model(
        amplitude * mask if plane == "amplitude" else amplitude, phase, incident,
        phase_mask=mask if plane == "phase" else None,
    )
    loss = (prediction * gain - target).square().mean()
    loss.backward()
    projected_step(optimizer, amplitude, phase)
    return loss, prediction


def sampled_patch_step(model, optimizer, amplitude, phase, illumination, target, origin,
                       *, amplitude_tiles=None, phase_tiles=None, gain=None, scale=1.0):
    """Do one selected-input patch update with the established loss denominator."""
    optimizer.zero_grad(set_to_none=True)
    prediction = model(amplitude, phase, illumination, origin=origin,
                       amplitude_tiles=amplitude_tiles, phase_tiles=phase_tiles)
    if gain is not None:
        prediction = prediction * gain
    loss = screen_mse_terms(prediction, target, origin, scale=scale)[0]
    loss.backward()
    projected_step(optimizer, amplitude, phase)
    return loss, prediction


def phase_estimator_backward(model, amplitude, phase, target, waves, ids, method,
                             *, second_waves=None, second_ids=None):
    loss, estimates = model.objective(
        amplitude, phase, waves, target, ids, method=method,
        second_waves=second_waves, second_ids=second_ids,
    )
    loss.backward()
    return loss, estimates


def phase_u_backward(model, amplitude, phase, waves, ids, target):
    estimates = model.estimates_independent_masks(amplitude, phase, waves, ids)
    loss = residual_u_statistic(estimates, target)
    loss.backward()
    return loss, estimates


def draw_two_plane_masks(case, amplitude_rng, phase_rng, wavefronts, retained, **options):
    """Use the historical independent mask streams for each enabled hologram."""
    amplitude_ids = ([draw_mask(amplitude_rng, retained, **options) for _ in range(wavefronts)]
                     if case != 'phase_only' else None)
    phase_ids = ([draw_mask(phase_rng if case == 'both_planes' else amplitude_rng, retained, **options)
                  for _ in range(wavefronts)] if case != 'amplitude_only' else None)
    return amplitude_ids, phase_ids


def two_plane_estimates(model, amplitude, phase, waves, ids, amplitude_batch, wave_batch=None):
    options = dict(amplitude_ids=ids[0], phase_ids=ids[1], amplitude_batch=amplitude_batch)
    if wave_batch is not None:
        return model.estimates_checkpointed(amplitude, phase, waves, **options, wave_batch=wave_batch)
    return model.estimates(amplitude, phase, waves, **options)


def two_plane_u_backward(model, amplitude, phase, waves, target, ids, amplitude_batch, wave_batch=None):
    estimates = two_plane_estimates(model, amplitude, phase, waves, ids, amplitude_batch, wave_batch)
    loss = residual_u_statistic(estimates, target)
    loss.backward()
    return loss, estimates
