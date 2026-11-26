"""Numerical step variants of the coherent inverse benchmark."""

import time

import torch

from optics.patch_sampling import sample_grid_patch, sample_inside_patch
from optics.shifted_asm_patch_manual import backward_patch as backward_patch_manual
from optics.shifted_asm_patch_manual import forward_patch as forward_patch_manual
from optics.tiled_inverse_ram import backward_pass, forward_pass


def benchmark_inverse_step(step, config, optimizer, phase, log_amplitude,
                           operator, target, patch_rng, fixed_rng, synchronize):
    optimizer.zero_grad(set_to_none=True)
    synchronize(config.device)
    t0 = time.perf_counter()
    origin = None
    if config.method == "tiled_manual":
        with torch.no_grad():
            amplitude = torch.exp(log_amplitude)
            output = forward_pass(phase, amplitude, operator)
            residual = output.abs().square() - target
            loss = residual.square().mean()
        synchronize(config.device)
        t1 = time.perf_counter()
        with torch.no_grad():
            output_grad = ((4.0 / config.n**2) * residual * output).to(torch.complex64)
            phi_grad, log_amp_grad = backward_pass(phase, amplitude, output_grad, operator)
            phase.grad = phi_grad
            log_amplitude.grad = log_amp_grad
        synchronize(config.device)
        t2 = time.perf_counter()
    elif config.method in ("patch_fixed_manual", "patch_random_manual"):
        if config.method == "patch_random_manual":
            top, left = sample_inside_patch(config.n, config.tile_size, patch_rng)
        else:
            top, left = sample_grid_patch(config.n, config.tile_size, fixed_rng)
        origin = [top, left]
        with torch.no_grad():
            amplitude = torch.exp(log_amplitude)
            output = forward_patch_manual(
                phase, amplitude, top, left, operator
            )
            truth = target[
                top:top+config.tile_size,
                left:left+config.tile_size,
            ]
            residual = output.abs().square() - truth
            loss = residual.square().mean()
        synchronize(config.device)
        t1 = time.perf_counter()
        with torch.no_grad():
            output_grad = (
                (4.0 / config.tile_size**2) * residual * output
            ).to(torch.complex64)
            phi_grad, log_amp_grad = backward_patch_manual(
                phase, amplitude, output_grad, top, left, operator
            )
            phase.grad = phi_grad
            log_amplitude.grad = log_amp_grad
        synchronize(config.device)
        t2 = time.perf_counter()
    else:
        amplitude = torch.exp(log_amplitude)
        u = amplitude * torch.exp(1j * phase)
        if config.method in ("full", "tiled_autograd", "tiled_sequential"):
            output = operator(u)
            truth = target
        else:
            if config.method == "patch_random":
                top, left = sample_inside_patch(config.n, config.tile_size, patch_rng)
            else:
                top, left = sample_grid_patch(config.n, config.tile_size, fixed_rng)
            output = operator(u, top, left)
            truth = target[top:top+config.tile_size, left:left+config.tile_size]
            origin = [top, left]
        loss = (output.abs().square() - truth).square().mean()
        synchronize(config.device)
        t1 = time.perf_counter()
        loss.backward()
        synchronize(config.device)
        t2 = time.perf_counter()
    optimizer.step()
    synchronize(config.device)
    t3 = time.perf_counter()
    return {
        "iteration": step, "loss": float(loss.detach()),
        "amplitude": float(log_amplitude.detach().exp()),
        "forward_seconds": t1-t0,
        "backward_seconds": t2-t1,
        "adam_seconds": t3-t2,
        "iteration_total_seconds": t3-t0,
        "patch_origin": origin,
    }
