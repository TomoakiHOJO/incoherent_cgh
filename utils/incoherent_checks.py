"""Independent small controls for the incoherent inverse experiments."""

import torch

from optics.phase_utils import make_initial_phase


def check_asm_masking(device, make_model, waves):
    n = 32
    model = make_model(n, device)
    illumination = waves(3, n, torch.Generator(device=device).manual_seed(99), device)
    amplitude = torch.ones((n, n), device=device, requires_grad=True)
    phase = make_initial_phase(n, device, "random", seed=23).requires_grad_()
    mask = torch.ones_like(amplitude, dtype=torch.bool)
    mask[:16, :16] = False
    mask[16:, 16:] = False

    def independently_masked(a, p, plane):
        intensity = []
        for field in illumination:
            if plane == "amplitude":
                a_masked = torch.where(mask, a, 0.)
            else:
                a_masked = a
            field = model.ph(a_masked * field) * torch.exp(1j * p)
            if plane == "phase":
                field = torch.where(mask, field, 0.)
            intensity.append(model.screens["Z1"](field).abs().square())
        return torch.stack(intensity).mean(0)

    result = {}
    for plane in (None, "amplitude", "phase"):
        actual = model(amplitude * mask if plane == "amplitude" else amplitude, phase, illumination,
                       phase_mask=mask if plane == "phase" else None)
        expected = independently_masked(amplitude, phase, plane)
        # Normalize the error scale for small fields before comparing gradients.
        scale = expected.detach().mean()
        reference_grads = torch.autograd.grad((expected / scale).square().mean(), (amplitude, phase))
        actual_grads = torch.autograd.grad((actual / scale).square().mean(), (amplitude, phase))
        differences = {}
        for key, batched, reference in zip(("intensity", "amplitude_grad", "phase_grad"),
                                          (actual, *actual_grads), (expected, *reference_grads)):
            relative = float(((batched-reference).norm() / reference.norm().clamp_min(1e-12)).detach())
            if not relative < 1e-5:
                raise AssertionError((plane, key, relative))
            differences[key] = relative
        if plane in ("amplitude", "phase"):
            blocked_gradient = actual_grads[0 if plane == "amplitude" else 1][~mask]
            if torch.count_nonzero(blocked_gradient).item() != 0:
                raise AssertionError(f"Blocked {plane} pixels received a nonzero gradient")
        result[str(plane)] = differences
    return result
