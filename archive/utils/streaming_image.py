"""Streaming target preparation, metrics, previews, and result persistence."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

import matplotlib
import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity

from archive.utils.direct_npy import DirectNpy2D

if TYPE_CHECKING:
    from utils.memory_monitor import RssSampler

matplotlib.use("Agg")
import matplotlib.pyplot as plt


class StreamingConfig(Protocol):
    """Configuration attributes required by streaming image operations."""

    n: int
    tile_size: int
    seed: int | None
    preview_max_size: int
    target_path: Path
    output_dir: Path


def _tile_origins(config: StreamingConfig):
    for row in range(0, config.n, config.tile_size):
        for column in range(0, config.n, config.tile_size):
            yield row, column


def create_target_file(config: StreamingConfig, path: Path) -> None:
    """Stream the legacy red-channel/Lanczos target into a float32 file."""
    with Image.open(config.target_path) as opened:
        source = opened.convert("RGB")
        target = DirectNpy2D.create(
            path, shape=(config.n, config.n), dtype=np.float32
        )
        try:
            halo = 3
            for row in range(0, config.n, config.tile_size):
                height = min(config.tile_size, config.n-row)
                extended_start = max(0, row-halo)
                extended_stop = min(config.n, row+height+halo)
                source_box = (
                    0.0,
                    extended_start * source.height / config.n,
                    float(source.width),
                    extended_stop * source.height / config.n,
                )
                resized_strip = source.resize(
                    (config.n, extended_stop-extended_start),
                    Image.Resampling.LANCZOS,
                    box=source_box,
                )
                strip = np.asarray(
                    resized_strip, dtype=np.float32
                )[row-extended_start:row-extended_start+height, :, 0]
                strip /= np.float32(255.0)
                target.write_tile(row, 0, strip)
                resized_strip.close()
            target.flush()
        finally:
            target.close()
            source.close()


def initialize_state(
    config: StreamingConfig, work_dir: Path
) -> dict[str, Path]:
    """Create phase, target, gradient, and Adam state files via Direct I/O."""
    paths = {
        "phase": work_dir / "phase_state.npy",
        "phase_m": work_dir / "phase_adam_m.npy",
        "phase_v": work_dir / "phase_adam_v.npy",
        "phase_grad": work_dir / "phase_gradient.npy",
        "output_grad": work_dir / "output_gradient.npy",
        "target": work_dir / "target_intensity.npy",
    }
    work_dir.mkdir(parents=True, exist_ok=True)
    create_target_file(config, paths["target"])
    stores = {
        name: DirectNpy2D.create(
            path,
            shape=(config.n, config.n),
            dtype=np.complex64 if name == "output_grad" else np.float32,
        )
        for name, path in paths.items()
        if name != "target"
    }
    generator = np.random.default_rng(config.seed)
    zeros = np.zeros((config.tile_size, config.tile_size), dtype=np.float32)
    try:
        for row, column in _tile_origins(config):
            phase = generator.uniform(
                0.0, 2.0*np.pi, size=zeros.shape
            ).astype(np.float32)
            stores["phase"].write_tile(row, column, phase)
            stores["phase_m"].write_tile(row, column, zeros)
            stores["phase_v"].write_tile(row, column, zeros)
            stores["phase_grad"].write_tile(row, column, zeros)
        for store in stores.values():
            store.flush()
    finally:
        for store in stores.values():
            store.close()
    return paths


def export_wrapped_phase(
    config: StreamingConfig, source: Path, destination: Path
) -> None:
    """Stream phase into the final ``[0, 2pi)`` float32 hologram file."""
    src = DirectNpy2D(source, "rb")
    dst = DirectNpy2D.create(
        destination, shape=(config.n, config.n), dtype=np.float32
    )
    try:
        for row, column in _tile_origins(config):
            tile = src.read_tile(
                row, column, config.tile_size, config.tile_size
            )
            dst.write_tile(row, column, np.remainder(tile, 2*np.pi))
        dst.flush()
    finally:
        src.close()
        dst.close()


def streaming_metrics(
    target_path: Path,
    reconstructed_path: Path,
    tile_rows: int,
) -> tuple[dict[str, float], dict[str, float], dict[str, float]]:
    """Compute exact MSE, PSNR, statistics, and halo-preserving SSIM."""
    target = DirectNpy2D(target_path, "rb")
    reconstructed = DirectNpy2D(reconstructed_path, "rb")
    if target.shape != reconstructed.shape:
        raise ValueError("metric input shapes differ")
    height, width = target.shape
    squared_error = target_sum = reconstructed_sum = 0.0
    count = height * width
    target_min = reconstructed_min = math.inf
    target_max = reconstructed_max = -math.inf
    try:
        for row in range(0, height, tile_rows):
            rows = min(tile_rows, height-row)
            a = target.read_tile(row, 0, rows, width).astype(np.float64)
            b = reconstructed.read_tile(row, 0, rows, width).astype(np.float64)
            squared_error += float(np.square(a-b).sum(dtype=np.float64))
            target_sum += float(a.sum(dtype=np.float64))
            reconstructed_sum += float(b.sum(dtype=np.float64))
            target_min = min(target_min, float(a.min()))
            target_max = max(target_max, float(a.max()))
            reconstructed_min = min(reconstructed_min, float(b.min()))
            reconstructed_max = max(reconstructed_max, float(b.max()))

        mse = squared_error / count
        psnr = math.inf if mse == 0 else 10.0*math.log10(1.0/mse)
        ssim_sum = 0.0
        ssim_count = 0
        radius = 5
        if height >= 11 and width >= 11:
            for core_start in range(radius, height-radius, tile_rows):
                core_stop = min(core_start+tile_rows, height-radius)
                read_start = max(0, core_start-radius)
                read_stop = min(height, core_stop+radius)
                a = target.read_tile(
                    read_start, 0, read_stop-read_start, width
                ).astype(np.float64)
                b = reconstructed.read_tile(
                    read_start, 0, read_stop-read_start, width
                ).astype(np.float64)
                _, ssim_map = structural_similarity(
                    a,
                    b,
                    gaussian_weights=True,
                    sigma=1.5,
                    use_sample_covariance=False,
                    win_size=11,
                    data_range=1.0,
                    channel_axis=None,
                    full=True,
                )
                local_start = core_start-read_start
                local_stop = core_stop-read_start
                values = ssim_map[local_start:local_stop, radius:-radius]
                ssim_sum += float(values.sum(dtype=np.float64))
                ssim_count += values.size
            ssim = ssim_sum / ssim_count
        else:
            ssim = math.nan
    finally:
        target.close()
        reconstructed.close()
    return (
        {"mse": mse, "psnr": psnr, "ssim": ssim},
        {"min": target_min, "max": target_max, "mean": target_sum/count},
        {
            "min": reconstructed_min,
            "max": reconstructed_max,
            "mean": reconstructed_sum/count,
        },
    )


def preview(path: Path, max_size: int) -> np.ndarray:
    """Sample a bounded-size nearest-neighbour preview without full loading."""
    store = DirectNpy2D(path, "rb")
    try:
        rows = np.linspace(
            0, store.shape[0]-1, min(store.shape[0], max_size), dtype=int
        )
        columns = np.linspace(
            0, store.shape[1]-1, min(store.shape[1], max_size), dtype=int
        )
        result = np.empty((len(rows), len(columns)), dtype=store.dtype)
        for index, row in enumerate(rows):
            result[index] = store.read_tile(
                int(row), 0, 1, store.shape[1]
            )[0, columns]
        return result
    finally:
        store.close()


def save_visualizations(
    config: StreamingConfig,
    phase_path: Path,
    target_path: Path,
    reconstructed_path: Path,
    losses: list[float],
    amplitudes: list[float],
) -> None:
    """Save bounded previews and optimization-history plots."""
    phase_image = preview(phase_path, config.preview_max_size)
    target_image = preview(target_path, config.preview_max_size)
    reconstructed = preview(reconstructed_path, config.preview_max_size)
    figure, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(phase_image, cmap="twilight", vmin=0, vmax=2*np.pi)
    axes[0].set_title("Phase hologram")
    axes[1].imshow(target_image, cmap="gray", vmin=0, vmax=1)
    axes[1].set_title("Target A")
    axes[2].imshow(
        np.clip(reconstructed, 0, 1), cmap="gray", vmin=0, vmax=1
    )
    axes[2].set_title("Reconstructed A")
    for axis in axes:
        axis.axis("off")
    figure.tight_layout()
    figure.savefig(config.output_dir / "inverse_result.png", dpi=150)
    plt.close(figure)

    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(losses)
    axes[0].set(xlabel="Iteration", ylabel="Loss", title="Optimization loss")
    axes[0].set_yscale("log")
    axes[1].plot(amplitudes)
    axes[1].set(
        xlabel="Iteration", ylabel="Amplitude", title="Optimized amplitude"
    )
    figure.tight_layout()
    figure.savefig(config.output_dir / "optimization_history.png", dpi=150)
    plt.close(figure)


def save_final_results(
    config: StreamingConfig,
    paths: dict[str, Path],
    reconstructed_path: Path,
    final_amplitude: float,
    final_loss: float,
    losses: list[float],
    amplitudes: list[float],
) -> dict[str, float]:
    """Save final arrays, exact streaming metrics, JSON, and figures."""
    phase_path = config.output_dir / "phase_hologram.npy"
    export_wrapped_phase(config, paths["phase"], phase_path)
    np.save(
        config.output_dir / "optimized_amplitude.npy",
        np.array(final_amplitude, dtype=np.float32),
    )
    metrics, target_stats, reconstructed_stats = streaming_metrics(
        paths["target"], reconstructed_path, config.tile_size
    )
    quality = {
        "data_range": 1.0,
        "streaming_evaluation": True,
        "ssim": {
            "exact_gaussian_window": True,
            "win_size": 11,
            "sigma": 1.5,
        },
        "planes": {
            "A": {
                "target_path": str(config.target_path),
                "reconstructed_path": str(reconstructed_path),
                "target_statistics": target_stats,
                "reconstructed_statistics": reconstructed_stats,
                "metrics": {
                    key: (
                        "Infinity" if math.isinf(value) and value > 0
                        else "-Infinity" if math.isinf(value)
                        else "NaN" if math.isnan(value)
                        else value
                    )
                    for key, value in metrics.items()
                },
            }
        },
        "final_loss": final_loss,
    }
    with (config.output_dir / "quality_metrics.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(quality, file, indent=2, ensure_ascii=False, allow_nan=False)
    save_visualizations(
        config,
        phase_path,
        paths["target"],
        reconstructed_path,
        losses,
        amplitudes,
    )
    return metrics


def iteration_metrics(
    step: int,
    loss: float,
    amplitude: float,
    forward: dict[str, float],
    backward: dict[str, float],
    update_seconds: float,
    total_seconds: float,
    sampler: RssSampler,
) -> dict[str, int | float]:
    """Assemble one row in the established optimization CSV schema."""
    return {
        "iteration": step-1,
        "loss": loss,
        "amplitude": amplitude,
        "forward_seconds": forward["total_seconds"],
        "backward_seconds": backward["total_seconds"],
        "adam_update_seconds": update_seconds,
        "iteration_total_seconds": total_seconds,
        "baseline_rss_bytes": sampler.baseline_rss_bytes,
        "peak_rss_bytes": sampler.peak_rss_bytes,
        "peak_additional_rss_bytes": max(
            sampler.peak_rss_bytes-sampler.baseline_rss_bytes, 0
        ),
        "forward_input_read_seconds": forward["input_read_seconds"],
        "forward_fft_seconds": forward["fft_seconds"],
        "forward_output_write_seconds": forward["output_write_seconds"],
        "backward_gradient_read_seconds": backward["gradient_read_seconds"],
        "backward_adjoint_seconds": backward["adjoint_seconds"],
        "backward_gradient_write_seconds": backward["gradient_write_seconds"],
    }
