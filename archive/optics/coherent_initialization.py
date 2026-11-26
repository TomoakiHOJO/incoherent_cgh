"""Coherent Gerchberg–Saxton and inverse-propagation baselines."""

import torch

from optics.phase_utils import wrap_phase_tensor


def project_amplitude(field, target_amplitude):
    return target_amplitude * torch.exp(1j * torch.angle(field))


def global_gs_step(field, target_a, target_b, forward_a, forward_b, backward_a, backward_b):
    """Project both target planes in parallel and return the next phase and field."""
    field_a = forward_a(field)
    field_b = forward_b(field)
    constrained_a = project_amplitude(field_a, target_a)
    constrained_b = project_amplitude(field_b, target_b)
    combined = (backward_a(constrained_a) + backward_b(constrained_b)) / 2.0
    phase = wrap_phase_tensor(torch.angle(combined))
    return phase, torch.exp(1j * phase)


def sequential_gs_step(field, target_a, target_b, to_a, to_b, to_input):
    """Project the targets along the input-to-A-to-B-to-input path."""
    field_a = project_amplitude(to_a(field), target_a)
    field_b = project_amplitude(to_b(field_a), target_b)
    phase = wrap_phase_tensor(torch.angle(to_input(field_b)))
    return phase, torch.exp(1j * phase)


def backpropagate_target(target_amplitude, backward, *, phase=None, phase_only=False):
    """Reconstruct an input field by propagating a prescribed target field back."""
    target = (target_amplitude.to(torch.complex64) if phase is None else
              target_amplitude * torch.exp(1j * phase))
    field = backward(target)
    input_phase = wrap_phase_tensor(torch.angle(field))
    if phase_only:
        input_amplitude = torch.ones_like(input_phase)
        field = input_amplitude * torch.exp(1j * input_phase)
    else:
        input_amplitude = torch.abs(field)
    return field, input_amplitude, input_phase


def superposed_phase_hologram(target_a, target_b, phase_a, phase_b, backward_a, backward_b):
    """Combine the two backpropagated target fields before projecting to unit amplitude."""
    field_a = backward_a(target_a * torch.exp(1j * phase_a))
    field_b = backward_b(target_b * torch.exp(1j * phase_b))
    phase = wrap_phase_tensor(torch.angle(field_a + field_b))
    return phase, torch.exp(1j * phase)
