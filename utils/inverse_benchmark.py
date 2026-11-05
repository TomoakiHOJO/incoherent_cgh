"""Single-process workers for inverse-CGH performance benchmarks."""

from __future__ import annotations

import gc
import time
from dataclasses import asdict, dataclass
from types import SimpleNamespace
from typing import Any

import torch

from optics.image_utils import load_target_intensity, mean_squared_error
from optics.propagation import AngularSpectrum
from optics.shifted_asm import TiledShiftedAngularSpectrum
from optics.tiled_shifted_asm_sequential import (
    SequentialTiledShiftedAngularSpectrum,
)
from optics.tiled_inverse_ram import (
    TiledInverseRamConfig,
    backward_pass,
    forward_pass,
)
from utils.benchmark_utils import process_peak_rss_bytes
from utils.memory_monitor import RssSampler


METHODS = (
    "full",
    "tiled_autograd",
    "tiled_sequential",
    "tiled_manual",
)


@dataclass(frozen=True)
class InverseBenchmarkConfig:
    """Configuration for one method, size, and independent trial."""

    method: str
    run: int
    n: int
    tile_size: int
    pitch: float
    wavelength: float
    z: float
    pad_factor: int
    bandlimit: bool
    lr: float
    num_iters: int
    seed: int
    device: str
    target_image_path: str
    warmup: int = 1
    rss_sample_interval_seconds: float = 0.001
    cpu_threads: int = 1

    def validate(self) -> None:
        """Reject invalid or incomparable benchmark settings."""
        if self.method not in METHODS:
            raise ValueError(f"unknown method: {self.method}")
        if self.n <= 0 or self.tile_size <= 0:
            raise ValueError("n and tile_size must be positive")
        if self.method != "full" and self.n % self.tile_size != 0:
            raise ValueError("tile_size must divide n for tiled methods")
        if self.pad_factor < 1:
            raise ValueError("pad_factor must be >= 1")
        if self.num_iters <= 0 or self.warmup < 0:
            raise ValueError("num_iters must be positive and warmup nonnegative")
        if self.cpu_threads <= 0:
            raise ValueError("cpu_threads must be positive")
        if self.device not in {"cpu", "cuda"}:
            raise ValueError("device must be 'cpu' or 'cuda'")


def synchronize(device: str) -> None:
    """Wait for queued CUDA work; remain a no-op on CPU."""
    if device == "cuda":
        torch.cuda.synchronize()


def current_cuda_memory(device: str) -> dict[str, int | None]:
    """Return current and peak CUDA allocator counters when applicable."""
    if device != "cuda":
        return {
            "cuda_allocated_bytes": None,
            "cuda_reserved_bytes": None,
            "cuda_peak_allocated_bytes": None,
            "cuda_peak_reserved_bytes": None,
        }
    return {
        "cuda_allocated_bytes": int(torch.cuda.memory_allocated()),
        "cuda_reserved_bytes": int(torch.cuda.memory_reserved()),
        "cuda_peak_allocated_bytes": int(
            torch.cuda.max_memory_allocated()
        ),
        "cuda_peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
    }


def estimate_peak_bytes(
    method: str,
    n: int,
    tile_size: int,
    pad_factor: int,
) -> int:
    """Return a conservative working-memory estimate for preflight checks."""
    real_full = n * n * 4
    complex_full = n * n * 8
    if method == "full":
        padded_complex = (pad_factor * n) ** 2 * 8
        return int(12 * padded_complex + 20 * real_full + 8 * complex_full)
    if n % tile_size != 0:
        raise ValueError("tile_size must divide n for tiled methods")
    tile_count = (n // tile_size) ** 2
    fft_pixels = (pad_factor * tile_size) ** 2
    if method == "tiled_autograd":
        pair_complex = tile_count * tile_count * fft_pixels * 8
        return int(6 * pair_complex + 24 * complex_full + 24 * real_full)
    if method == "tiled_sequential":
        pair_complex = tile_count * tile_count * fft_pixels * 8
        return int(8 * pair_complex + 24 * complex_full + 24 * real_full)
    if method == "tiled_manual":
        tile_workspace = fft_pixels * 8
        return int(
            12 * complex_full + 20 * real_full + 16 * tile_workspace
        )
    raise ValueError(f"unknown method: {method}")


def _initial_phase(config: InverseBenchmarkConfig) -> torch.Tensor:
    """Generate identical CPU random values before moving to the device."""
    generator = torch.Generator(device="cpu")
    generator.manual_seed(config.seed)
    phase = 2 * torch.pi * torch.rand(
        (config.n, config.n),
        generator=generator,
        dtype=torch.float32,
        device="cpu",
    )
    return phase.to(config.device)


def _initialize(config: InverseBenchmarkConfig) -> dict[str, Any]:
    target = load_target_intensity(
        config.target_image_path,
        config.n,
        config.device,
        channel="red",
        normalization=None,
    )
    if config.method == "full":
        propagation: Any = AngularSpectrum(
            cfg=SimpleNamespace(
                nx=config.n,
                ny=config.n,
                lambdas=config.wavelength,
            ),
            z=config.z,
            pitch_x=config.pitch,
            pitch_y=config.pitch,
            pad_factor=config.pad_factor,
        ).to(config.device)
    elif config.method == "tiled_autograd":
        propagation = TiledShiftedAngularSpectrum(
            field_size=config.n,
            tile_size=config.tile_size,
            wavelength=config.wavelength,
            z=config.z,
            pitch=config.pitch,
            pad_factor=config.pad_factor,
            bandlimit=config.bandlimit,
        ).to(config.device)
    elif config.method == "tiled_sequential":
        propagation = SequentialTiledShiftedAngularSpectrum(
            field_size=config.n,
            tile_size=config.tile_size,
            wavelength=config.wavelength,
            z=config.z,
            pitch=config.pitch,
            pad_factor=config.pad_factor,
            bandlimit=config.bandlimit,
        ).to(config.device)
    else:
        propagation = TiledInverseRamConfig(
            n=config.n,
            tile_size=config.tile_size,
            pitch=config.pitch,
            wavelength=config.wavelength,
            z=config.z,
            pad_factor=config.pad_factor,
            bandlimit=config.bandlimit,
        )

    phase = torch.nn.Parameter(_initial_phase(config))
    log_amplitude = torch.nn.Parameter(
        torch.tensor(0.0, dtype=torch.float32, device=config.device)
    )
    optimizer = torch.optim.Adam(
        [phase, log_amplitude],
        lr=config.lr,
    )
    return {
        "target": target,
        "propagation": propagation,
        "phase": phase,
        "log_amplitude": log_amplitude,
        "optimizer": optimizer,
    }


def _autograd_step(
    config: InverseBenchmarkConfig,
    state: dict[str, Any],
    sampler: RssSampler,
    iteration: int,
) -> dict[str, int | float | None]:
    optimizer = state["optimizer"]
    optimizer.zero_grad()
    if config.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    sampler.start()
    synchronize(config.device)
    iteration_started = time.perf_counter()

    forward_started = iteration_started
    amplitude = torch.exp(state["log_amplitude"])
    input_field = amplitude * torch.exp(1j * state["phase"])
    output_field = state["propagation"](input_field)
    intensity = torch.abs(output_field) ** 2
    loss = mean_squared_error(state["target"], intensity)
    synchronize(config.device)
    forward_seconds = time.perf_counter() - forward_started

    backward_started = time.perf_counter()
    loss.backward()
    synchronize(config.device)
    backward_seconds = time.perf_counter() - backward_started

    adam_started = time.perf_counter()
    optimizer.step()
    synchronize(config.device)
    adam_seconds = time.perf_counter() - adam_started
    iteration_total_seconds = time.perf_counter() - iteration_started
    sampler.stop()
    cuda = current_cuda_memory(config.device)
    return {
        "method": config.method,
        "run": config.run,
        "iteration": iteration,
        "loss": float(loss.item()),
        "amplitude": float(torch.exp(state["log_amplitude"]).item()),
        "forward_seconds": forward_seconds,
        "backward_seconds": backward_seconds,
        "adam_seconds": adam_seconds,
        "iteration_total_seconds": iteration_total_seconds,
        "iteration_baseline_rss_bytes": sampler.baseline_rss_bytes,
        "iteration_peak_rss_bytes": sampler.peak_rss_bytes,
        "iteration_peak_additional_rss_bytes": max(
            sampler.peak_rss_bytes - sampler.baseline_rss_bytes,
            0,
        ),
        "rss_sample_count": sampler.sample_count,
        **cuda,
    }


def _manual_step(
    config: InverseBenchmarkConfig,
    state: dict[str, Any],
    sampler: RssSampler,
    iteration: int,
) -> dict[str, int | float | None]:
    optimizer = state["optimizer"]
    optimizer.zero_grad()
    if config.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    sampler.start()
    synchronize(config.device)
    iteration_started = time.perf_counter()

    forward_started = iteration_started
    with torch.no_grad():
        amplitude = torch.exp(state["log_amplitude"])
        output_field = forward_pass(
            state["phase"], amplitude, state["propagation"]
        )
        intensity = output_field.abs().square()
        residual = intensity - state["target"]
        loss = residual.square().mean()
    synchronize(config.device)
    forward_seconds = time.perf_counter() - forward_started

    backward_started = time.perf_counter()
    with torch.no_grad():
        output_gradient = (
            (4.0 / config.n**2) * residual * output_field
        ).to(torch.complex64)
        phase_gradient, log_amplitude_gradient = backward_pass(
            state["phase"],
            amplitude,
            output_gradient,
            state["propagation"],
        )
    synchronize(config.device)
    backward_seconds = time.perf_counter() - backward_started

    state["phase"].grad = phase_gradient
    state["log_amplitude"].grad = log_amplitude_gradient
    adam_started = time.perf_counter()
    optimizer.step()
    synchronize(config.device)
    adam_seconds = time.perf_counter() - adam_started
    iteration_total_seconds = time.perf_counter() - iteration_started
    sampler.stop()
    cuda = current_cuda_memory(config.device)
    return {
        "method": config.method,
        "run": config.run,
        "iteration": iteration,
        "loss": float(loss.item()),
        "amplitude": float(torch.exp(state["log_amplitude"]).item()),
        "forward_seconds": forward_seconds,
        "backward_seconds": backward_seconds,
        "adam_seconds": adam_seconds,
        "iteration_total_seconds": iteration_total_seconds,
        "iteration_baseline_rss_bytes": sampler.baseline_rss_bytes,
        "iteration_peak_rss_bytes": sampler.peak_rss_bytes,
        "iteration_peak_additional_rss_bytes": max(
            sampler.peak_rss_bytes - sampler.baseline_rss_bytes,
            0,
        ),
        "rss_sample_count": sampler.sample_count,
        **cuda,
    }


def _warmup(
    config: InverseBenchmarkConfig,
    state: dict[str, Any],
) -> dict[str, float | int | None]:
    """Warm FFT and Adam paths using disposable parameters and state."""
    if config.warmup == 0:
        cuda = current_cuda_memory(config.device)
        return {
            "seconds": 0.0,
            "cuda_peak_allocated_bytes": cuda["cuda_peak_allocated_bytes"],
            "cuda_peak_reserved_bytes": cuda["cuda_peak_reserved_bytes"],
        }
    dummy_state = dict(state)
    dummy_state["phase"] = torch.nn.Parameter(
        state["phase"].detach().clone()
    )
    dummy_state["log_amplitude"] = torch.nn.Parameter(
        state["log_amplitude"].detach().clone()
    )
    dummy_state["optimizer"] = torch.optim.Adam(
        [dummy_state["phase"], dummy_state["log_amplitude"]],
        lr=config.lr,
    )
    started = time.perf_counter()
    rows = []
    for step in range(config.warmup):
        sampler = RssSampler(config.rss_sample_interval_seconds)
        if config.method == "tiled_manual":
            row = _manual_step(config, dummy_state, sampler, step)
        else:
            row = _autograd_step(config, dummy_state, sampler, step)
        rows.append(row)
    synchronize(config.device)
    elapsed = time.perf_counter() - started
    del dummy_state
    gc.collect()
    cuda_allocated = [
        row["cuda_peak_allocated_bytes"] for row in rows
        if row["cuda_peak_allocated_bytes"] is not None
    ]
    cuda_reserved = [
        row["cuda_peak_reserved_bytes"] for row in rows
        if row["cuda_peak_reserved_bytes"] is not None
    ]
    return {
        "seconds": elapsed,
        "cuda_peak_allocated_bytes": (
            max(cuda_allocated) if cuda_allocated else None
        ),
        "cuda_peak_reserved_bytes": (
            max(cuda_reserved) if cuda_reserved else None
        ),
    }


@torch.no_grad()
def _evaluate_loss(
    config: InverseBenchmarkConfig,
    state: dict[str, Any],
) -> tuple[float, float]:
    """Evaluate the post-update loss without creating an autograd graph."""
    amplitude = torch.exp(state["log_amplitude"])
    if config.method == "tiled_manual":
        output = forward_pass(
            state["phase"], amplitude, state["propagation"]
        )
    else:
        input_field = amplitude * torch.exp(1j * state["phase"])
        output = state["propagation"](input_field)
    intensity = output.abs().square()
    loss = mean_squared_error(state["target"], intensity)
    synchronize(config.device)
    return float(loss.item()), float(amplitude.item())


def run_trial(config: InverseBenchmarkConfig) -> dict[str, Any]:
    """Run one isolated benchmark trial without writing files."""
    config.validate()
    if config.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    torch.set_num_threads(config.cpu_threads)
    if hasattr(torch, "set_num_interop_threads"):
        try:
            torch.set_num_interop_threads(config.cpu_threads)
        except RuntimeError:
            pass
    if config.device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    overall_sampler = RssSampler(config.rss_sample_interval_seconds)
    overall_sampler.start()
    run_started = time.perf_counter()
    initialization_started = time.perf_counter()
    state = _initialize(config)
    synchronize(config.device)
    initialization_seconds = time.perf_counter() - initialization_started
    post_initialization_rss_bytes = overall_sampler.current_rss_bytes()
    post_initialization_cuda = current_cuda_memory(config.device)

    warmup_metrics = _warmup(config, state)
    warmup_seconds = float(warmup_metrics["seconds"])
    post_warmup_rss_bytes = overall_sampler.current_rss_bytes()
    optimization_started = time.perf_counter()
    iteration_rows = []
    for iteration in range(config.num_iters):
        sampler = RssSampler(config.rss_sample_interval_seconds)
        if config.method == "tiled_manual":
            row = _manual_step(config, state, sampler, iteration)
        else:
            row = _autograd_step(config, state, sampler, iteration)
        row.update(
            {
                "n": config.n,
                "tile_size": (
                    None if config.method == "full" else config.tile_size
                ),
                "pad_factor": config.pad_factor,
            }
        )
        iteration_rows.append(row)
    optimization_total_seconds = time.perf_counter() - optimization_started
    validation_started = time.perf_counter()
    final_loss, final_amplitude = _evaluate_loss(config, state)
    validation_seconds = time.perf_counter() - validation_started
    synchronize(config.device)
    overall_sampler.stop()
    final_cuda = current_cuda_memory(config.device)
    run_total_seconds = time.perf_counter() - run_started
    cuda_allocated_peaks = [
        value for value in (
            post_initialization_cuda["cuda_peak_allocated_bytes"],
            warmup_metrics["cuda_peak_allocated_bytes"],
            *(row["cuda_peak_allocated_bytes"] for row in iteration_rows),
            final_cuda["cuda_peak_allocated_bytes"],
        ) if value is not None
    ]
    cuda_reserved_peaks = [
        value for value in (
            post_initialization_cuda["cuda_peak_reserved_bytes"],
            warmup_metrics["cuda_peak_reserved_bytes"],
            *(row["cuda_peak_reserved_bytes"] for row in iteration_rows),
            final_cuda["cuda_peak_reserved_bytes"],
        ) if value is not None
    ]

    return {
        "status": "success",
        "config": asdict(config),
        "initial_rss_bytes": overall_sampler.baseline_rss_bytes,
        "post_initialization_rss_bytes": post_initialization_rss_bytes,
        "post_warmup_rss_bytes": post_warmup_rss_bytes,
        "sampled_process_peak_rss_bytes": overall_sampler.peak_rss_bytes,
        "process_peak_rss_bytes": process_peak_rss_bytes(),
        "rss_sample_count": overall_sampler.sample_count,
        "initialization_seconds": initialization_seconds,
        "warmup_seconds": warmup_seconds,
        "optimization_total_seconds": optimization_total_seconds,
        "validation_seconds": validation_seconds,
        "initialization_plus_optimization_seconds": (
            initialization_seconds + optimization_total_seconds
        ),
        "run_total_seconds": run_total_seconds,
        "initial_loss": iteration_rows[0]["loss"],
        "final_loss": final_loss,
        "final_amplitude": final_amplitude,
        "post_initialization_cuda": post_initialization_cuda,
        "final_cuda": final_cuda,
        "cuda_process_peak_allocated_bytes": (
            max(cuda_allocated_peaks) if cuda_allocated_peaks else None
        ),
        "cuda_process_peak_reserved_bytes": (
            max(cuda_reserved_peaks) if cuda_reserved_peaks else None
        ),
        "iterations": iteration_rows,
    }
