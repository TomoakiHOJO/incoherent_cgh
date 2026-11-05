"""Out-of-core one-plane CGH optimization with explicit adjoint gradients."""

from __future__ import annotations

import argparse
import csv
import json
import math
import resource
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from optics.experiment_utils import get_output_directory
from optics.shifted_asm import validate_shifted_asm_mask_options
from optics.out_of_core_adam import adam_update
from optics.tiled_inverse import backward_pass, forward_pass, run_warmup
from utils.memory_monitor import RssSampler, iteration_metrics
from utils.streaming_image import (
    initialize_state,
    save_final_results,
)

# User-editable defaults for VS Code Code Runner.
DEVICE = "cpu"
N = 256
TILE_SIZE = 64
PITCH = 10e-6
WAVELENGTH = 633e-9
Z = 0.03
PAD_FACTOR = 2
BANDLIMIT = True
MASK_TYPE = "hard"  # "hard", "soft", or "inward"
BOUNDARY_WEIGHT = 0.5  # hard only: 0, 0.5, or 1
MASK_DELTA_PIXELS = 16.0  # soft/inward half width in gradient/pitch units
NYQUIST_AVERAGE = False  # opt in to averaging +/- Nyquist endpoints
NUM_ITERS = 2000
LR = 0.05
BETA1 = 0.9
BETA2 = 0.999
EPS = 1e-8
OUTPUT_MODE = "direct"
WARMUP = 0
SEED = None
PREVIEW_MAX_SIZE = 1024
TARGET_IMAGE_PATH = PROJECT_ROOT / "data" / "targets" / "pepper.tiff"
OUTPUT_DIR = get_output_directory(PROJECT_ROOT, __file__)

CSV_FIELDS = (
    "iteration", "loss", "amplitude", "forward_seconds",
    "backward_seconds", "adam_update_seconds", "iteration_total_seconds",
    "baseline_rss_bytes", "peak_rss_bytes", "peak_additional_rss_bytes",
    "forward_input_read_seconds", "forward_fft_seconds",
    "forward_output_write_seconds", "backward_gradient_read_seconds",
    "backward_adjoint_seconds", "backward_gradient_write_seconds",
)


@dataclass(frozen=True)
class Config:
    """Complete experiment configuration shared with reusable modules."""

    device: str
    n: int
    tile_size: int
    pitch: float
    wavelength: float
    z: float
    pad_factor: int
    bandlimit: bool
    num_iters: int
    lr: float
    beta1: float
    beta2: float
    eps: float
    output_mode: str
    warmup: int
    seed: int | None
    preview_max_size: int
    target_path: Path
    output_dir: Path
    mask_type: str = "hard"
    boundary_weight: float = 0.5
    mask_delta_pixels: float = 16.0
    nyquist_average: bool = False


def parse_args() -> Config:
    """Parse CLI overrides while preserving the Code Runner defaults."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default=DEVICE)
    parser.add_argument("--n", type=int, default=N)
    parser.add_argument("--tile-size", type=int, default=TILE_SIZE)
    parser.add_argument("--pitch", type=float, default=PITCH)
    parser.add_argument("--wavelength", type=float, default=WAVELENGTH)
    parser.add_argument("--z", type=float, default=Z)
    parser.add_argument("--pad-factor", type=int, default=PAD_FACTOR)
    parser.add_argument(
        "--bandlimit", action=argparse.BooleanOptionalAction, default=BANDLIMIT
    )
    parser.add_argument("--num-iters", type=int, default=NUM_ITERS)
    parser.add_argument("--mask-type", choices=("hard", "soft", "inward"), default=MASK_TYPE)
    parser.add_argument("--boundary-weight", type=float, choices=(0, 0.5, 1), default=BOUNDARY_WEIGHT)
    parser.add_argument("--mask-delta-pixels", type=float, default=MASK_DELTA_PIXELS)
    parser.add_argument("--nyquist-average", action=argparse.BooleanOptionalAction, default=NYQUIST_AVERAGE)
    parser.add_argument("--lr", type=float, default=LR)
    parser.add_argument("--beta1", type=float, default=BETA1)
    parser.add_argument("--beta2", type=float, default=BETA2)
    parser.add_argument("--eps", type=float, default=EPS)
    parser.add_argument("--output-mode", choices=("direct",), default=OUTPUT_MODE)
    parser.add_argument("--warmup", type=int, default=WARMUP)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--preview-max-size", type=int, default=PREVIEW_MAX_SIZE)
    parser.add_argument("--target", type=Path, default=TARGET_IMAGE_PATH)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    return Config(
        args.device, args.n, args.tile_size, args.pitch, args.wavelength,
        args.z, args.pad_factor, args.bandlimit, args.num_iters, args.lr,
        args.beta1, args.beta2, args.eps, args.output_mode, args.warmup,
        args.seed, args.preview_max_size, args.target.resolve(),
        args.output_dir.resolve(),
        args.mask_type, args.boundary_weight, args.mask_delta_pixels,
        args.nyquist_average,
    )


def validate_config(config: Config) -> None:
    """Reject invalid experiment settings before creating output files."""
    if config.bandlimit:
        validate_shifted_asm_mask_options(
            config.mask_type, config.boundary_weight, config.mask_delta_pixels,
            nyquist_average=config.nyquist_average,
        )
    if config.n < 1 or config.tile_size < 1 or config.n % config.tile_size:
        raise ValueError("N and TILE_SIZE must be positive and evenly divisible")
    if min(config.pitch, config.wavelength, config.z) <= 0:
        raise ValueError("PITCH, WAVELENGTH, and Z must be positive")
    if config.pad_factor < 1 or config.num_iters < 0 or config.warmup < 0:
        raise ValueError("PAD_FACTOR >= 1 and iteration counts >= 0 are required")
    if config.lr <= 0 or config.eps <= 0:
        raise ValueError("LR and EPS must be positive")
    if not 0 <= config.beta1 < 1 or not 0 <= config.beta2 < 1:
        raise ValueError("BETA1 and BETA2 must be in [0, 1)")
    if config.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    if not config.target_path.is_file() or config.preview_max_size < 1:
        raise ValueError("TARGET must exist and PREVIEW_MAX_SIZE must be positive")


def optimize(config: Config, paths: dict[str, Path]) -> tuple[list, list, float]:
    """Run Forward -> Backward -> Adam and append the unchanged CSV schema."""
    log_amplitude = log_m = log_v = 0.0
    losses, amplitudes = [], []
    metrics_path = config.output_dir / "optimization_metrics.csv"
    with metrics_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for step in range(1, config.num_iters+1):
            sampler = RssSampler()
            sampler.start()
            started = time.perf_counter()
            amplitude = math.exp(log_amplitude)
            loss, forward = forward_pass(config, paths, amplitude)
            log_gradient, backward = backward_pass(config, paths, amplitude)
            log_amplitude, log_m, log_v, update_seconds = adam_update(
                config, paths, step, log_amplitude, log_m, log_v, log_gradient
            )
            sampler.stop()
            updated_amplitude = math.exp(log_amplitude)
            losses.append(loss)
            amplitudes.append(updated_amplitude)
            row = iteration_metrics(
                step, loss, updated_amplitude, forward, backward,
                update_seconds, time.perf_counter()-started, sampler,
            )
            writer.writerow(row)
            file.flush()
            if (step-1) % 100 == 0 or step == config.num_iters:
                print(
                    f"step {step-1:4d}, loss={loss:.8g}, "
                    f"amplitude={updated_amplitude:.8g}, "
                    f"time={row['iteration_total_seconds']:.3f}s, "
                    f"peak_additional_rss={row['peak_additional_rss_bytes']}",
                    flush=True,
                )
    return losses, amplitudes, math.exp(log_amplitude)


def main() -> None:
    """Initialize state, optimize, and request streaming final persistence."""
    config = parse_args()
    validate_config(config)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    paths = initialize_state(config, config.output_dir / "working_state")
    run_warmup(config)
    losses, amplitudes, final_amplitude = optimize(config, paths)
    reconstructed_path = config.output_dir / "reconstructed_A.npy"
    final_loss, _ = forward_pass(
        config, paths, final_amplitude, reconstructed_path
    )
    save_final_results(
        config, paths, reconstructed_path, final_amplitude, final_loss,
        losses, amplitudes,
    )
    config_json = asdict(config)
    config_json.update(
        target_path=str(config.target_path), output_dir=str(config.output_dir),
        process_peak_rss_bytes=(
            int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            if sys.platform == "darwin"
            else int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
        ),
    )
    with (config.output_dir / "run_config.json").open("w", encoding="utf-8") as file:
        json.dump(config_json, file, indent=2, ensure_ascii=False)
    print(f"Final amplitude: {final_amplitude:.8g}")
    print(f"Final loss: {final_loss:.8g}")
    print(f"Saved to: {config.output_dir}")


if __name__ == "__main__":
    main()
