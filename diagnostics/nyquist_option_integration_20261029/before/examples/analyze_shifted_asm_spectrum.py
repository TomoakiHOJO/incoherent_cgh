"""Analyze the input spectra and band-limit losses of tiled shifted ASM.

This script measures spectral power retained by the shifted-ASM band-limit
mask.  It does not propagate the fields, so the resulting eta values are not
output-plane optical intensities or reconstruction-error metrics.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
import sys

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from optics.experiment_utils import get_output_directory
from optics.shifted_asm import (
    center_pad_shifted_asm_tile,
    shifted_asm_bandlimit_mask,
    shifted_asm_frequency_grid,
)


# -----------------------------------------------------------------------------
# Experiment settings
# -----------------------------------------------------------------------------
N = 256
TILE = 64
PITCH = 10e-6
WAVELENGTH = 633e-9
PAD_FACTOR = 2
DISTANCES = {"A": 0.03, "B": 0.05}

# Tile coordinates are zero-based (row, column), matching tiles().
REPRESENTATIVE_INPUT_TILE = (1, 1)
REPRESENTATIVE_OUTPUT_TILES = ((1, 1), (1, 2), (1, 3), (3, 3))
DB_FLOOR = -60.0

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DATA_DIR = PROJECT_ROOT / "outputs" / "inverseAandBsinpuku"
AMPLITUDE_PATH = DATA_DIR / "optimized_amplitude.npy"
PHASE_PATH = DATA_DIR / "phase_hologram.npy"


def tiles(size: int = N, tile_size: int = TILE):
    """Return tiles in the same row-major order as tiled_shifted_asm.py."""
    if size <= 0 or tile_size <= 0 or size % tile_size != 0:
        raise ValueError("size must be positive and divisible by tile_size")
    count = size // tile_size
    return [
        (
            row,
            column,
            slice(row * tile_size, (row + 1) * tile_size),
            slice(column * tile_size, (column + 1) * tile_size),
        )
        for row in range(count)
        for column in range(count)
    ]


def load_input_field(
    amplitude_path: Path,
    phase_path: Path,
    *,
    size: int,
    device: str,
) -> torch.Tensor:
    """Load the optimized amplitude and phase using the propagation convention."""
    for path in (amplitude_path, phase_path):
        if not path.is_file():
            raise FileNotFoundError(f"Missing input data: {path}")

    amplitude = np.load(amplitude_path)
    phase = np.load(phase_path)
    if phase.shape != (size, size):
        raise ValueError(f"Expected phase {(size, size)}, got {phase.shape}")
    if amplitude.shape not in ((), (size, size)):
        raise ValueError(
            f"Expected scalar or {(size, size)} amplitude, got {amplitude.shape}"
        )

    amplitude_tensor = torch.as_tensor(
        amplitude, dtype=torch.float32, device=device
    )
    phase_tensor = torch.as_tensor(phase, dtype=torch.float32, device=device)
    return (amplitude_tensor * torch.exp(1j * phase_tensor)).to(torch.complex64)


def tile_spectra(
    field: torch.Tensor,
    tile_list,
    *,
    pad_factor: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute every padded tile FFT once and return spectra and powers."""
    spectra = []
    powers = []
    for _, _, row_slice, column_slice in tile_list:
        padded, _ = center_pad_shifted_asm_tile(
            field[row_slice, column_slice], pad_factor
        )
        spectrum = torch.fft.fft2(padded)
        spectra.append(spectrum)
        powers.append(torch.abs(spectrum).square().to(torch.float64))
    return torch.stack(spectra), torch.stack(powers)


def relative_db(power: np.ndarray, reference: float, floor_db: float) -> np.ndarray:
    """Convert a power array to dB for display without modifying source data."""
    if floor_db >= 0:
        raise ValueError("floor_db must be negative")
    reference = max(float(reference), np.finfo(np.float64).tiny)
    ratio_floor = 10.0 ** (floor_db / 10.0)
    return 10.0 * np.log10(np.maximum(power / reference, ratio_floor))


def frequency_axis(fft_size: int, pitch: float) -> np.ndarray:
    return np.fft.fftshift(np.fft.fftfreq(fft_size, d=pitch))


def shifted_for_plot(array: torch.Tensor) -> np.ndarray:
    """Shift frequency zero to center and transpose axis0=fx for plotting."""
    shifted = torch.fft.fftshift(array, dim=(-2, -1))
    return shifted.detach().cpu().numpy().T


def frequency_extent(axis: np.ndarray) -> tuple[float, float, float, float]:
    if axis.size == 1:
        half_bin = 0.5
    else:
        half_bin = (axis[1] - axis[0]) / 2
    return (
        axis[0] - half_bin,
        axis[-1] + half_bin,
        axis[0] - half_bin,
        axis[-1] + half_bin,
    )


def plot_db_image(ax, power, frequency, reference, floor_db, *, title):
    image = ax.imshow(
        relative_db(shifted_for_plot(power), reference, floor_db),
        origin="lower",
        extent=frequency_extent(frequency),
        cmap="magma",
        vmin=floor_db,
        vmax=0,
        aspect="equal",
    )
    ax.set_title(title)
    ax.set_xlabel("fx [cycles/m]")
    ax.set_ylabel("fy [cycles/m]")
    ax.ticklabel_format(axis="both", style="sci", scilimits=(0, 0))
    return image


def plot_linear_image(ax, power, frequency, reference, *, title):
    image = ax.imshow(
        shifted_for_plot(power) / max(reference, 1e-30),
        origin="lower",
        extent=frequency_extent(frequency),
        cmap="magma",
        vmin=0,
        vmax=1,
        aspect="equal",
    )
    ax.set_title(title)
    ax.set_xlabel("fx [cycles/m]")
    ax.set_ylabel("fy [cycles/m]")
    ax.ticklabel_format(axis="both", style="sci", scilimits=(0, 0))
    return image


def save_slm_spectrum(field: torch.Tensor, output_directory: Path) -> None:
    power = torch.abs(torch.fft.fft2(field)).square().to(torch.float64)
    reference = power.max().item()
    frequency = frequency_axis(field.shape[0], PITCH)

    for scale in ("linear", "log"):
        fig, ax = plt.subplots(figsize=(7, 6))
        if scale == "linear":
            image = plot_linear_image(
                ax,
                power,
                frequency,
                reference,
                title="Full SLM Fourier power spectrum (linear scale)",
            )
            colorbar_label = "Normalized power [linear], maximum = 1"
        else:
            image = plot_db_image(
                ax,
                power,
                frequency,
                reference,
                DB_FLOOR,
                title="Full SLM Fourier power spectrum (log scale)",
            )
            colorbar_label = "Relative power [dB], maximum = 0 dB"
        colorbar = fig.colorbar(image, ax=ax)
        colorbar.set_label(colorbar_label)
        fig.tight_layout()
        fig.savefig(output_directory / f"slm_spectrum_{scale}.png", dpi=180)
        plt.close(fig)


def save_tile_spectra(
    powers: torch.Tensor,
    tile_list,
    output_directory: Path,
) -> None:
    fft_size = powers.shape[-1]
    frequency = frequency_axis(fft_size, PITCH)
    reference = powers.max().item()
    tile_count_per_axis = N // TILE

    for scale in ("linear", "log"):
        fig, axes = plt.subplots(
            tile_count_per_axis,
            tile_count_per_axis,
            figsize=(13, 11),
            sharex=True,
            sharey=True,
            constrained_layout=True,
        )
        image = None
        for index, ((row, column, _, _), ax) in enumerate(
            zip(tile_list, np.asarray(axes).flat)
        ):
            title = f"tile {index}: ({row}, {column})"
            if scale == "linear":
                image = plot_linear_image(
                    ax, powers[index], frequency, reference, title=title
                )
            else:
                image = plot_db_image(
                    ax,
                    powers[index],
                    frequency,
                    reference,
                    DB_FLOOR,
                    title=title,
                )
        fig.supxlabel("fx [cycles/m]")
        fig.supylabel("fy [cycles/m]")
        colorbar = fig.colorbar(image, ax=axes, shrink=0.85)
        if scale == "linear":
            colorbar.set_label(
                "Normalized power [linear], global tile maximum = 1"
            )
        else:
            colorbar.set_label(
                "Relative power [dB], global tile maximum = 0 dB"
            )
        fig.suptitle(
            f"Padded input-tile spectra ({scale} scale, "
            f"FFT {fft_size}x{fft_size}, PAD_FACTOR={PAD_FACTOR})"
        )
        fig.savefig(output_directory / f"tile_spectra_{scale}.png", dpi=180)
        plt.close(fig)


def tile_index(tile_coordinate: tuple[int, int], tiles_per_axis: int) -> int:
    row, column = tile_coordinate
    if not (0 <= row < tiles_per_axis and 0 <= column < tiles_per_axis):
        raise ValueError(
            f"Tile coordinate {tile_coordinate} is outside "
            f"0..{tiles_per_axis - 1}"
        )
    return row * tiles_per_axis + column


def save_representative_spectrum(
    powers: torch.Tensor,
    output_directory: Path,
) -> None:
    index = tile_index(REPRESENTATIVE_INPUT_TILE, N // TILE)
    power = powers[index]
    frequency = frequency_axis(power.shape[-1], PITCH)
    reference = power.max().item()

    for scale in ("linear", "log"):
        fig, ax = plt.subplots(figsize=(7, 6))
        title = (
            f"Input tile {index} {REPRESENTATIVE_INPUT_TILE} spectrum "
            f"({scale} scale, FFT {power.shape[-1]}x{power.shape[-1]})"
        )
        if scale == "linear":
            image = plot_linear_image(
                ax, power, frequency, reference, title=title
            )
            colorbar_label = "Normalized power [linear], tile maximum = 1"
        else:
            image = plot_db_image(
                ax,
                power,
                frequency,
                reference,
                DB_FLOOR,
                title=title,
            )
            colorbar_label = "Relative power [dB], tile maximum = 0 dB"
        colorbar = fig.colorbar(image, ax=ax)
        colorbar.set_label(colorbar_label)
        fig.tight_layout()
        fig.savefig(
            output_directory / f"representative_tile_spectrum_{scale}.png",
            dpi=180,
        )
        plt.close(fig)


def mask_for_pair(
    FX: torch.Tensor,
    FY: torch.Tensor,
    input_coordinate: tuple[int, int],
    output_coordinate: tuple[int, int],
    z: float,
) -> torch.Tensor:
    shift_x = (output_coordinate[0] - input_coordinate[0]) * TILE * PITCH
    shift_y = (output_coordinate[1] - input_coordinate[1]) * TILE * PITCH
    return shifted_asm_bandlimit_mask(
        FX,
        FY,
        wavelength=WAVELENGTH,
        z=z,
        pitch=PITCH,
        shift_x=shift_x,
        shift_y=shift_y,
    )


def retained_fraction(power: torch.Tensor, mask: torch.Tensor) -> float:
    total = power.sum()
    if total.item() <= 0:
        return 0.0
    # The band-limit mask weights amplitudes, so spectral power uses |mask|^2.
    eta = (power * mask.abs().square()).sum() / total
    return float(torch.clamp(eta, 0.0, 1.0).item())


def save_bandlimit_comparison(
    label: str,
    z: float,
    representative_power: torch.Tensor,
    FX: torch.Tensor,
    FY: torch.Tensor,
    output_directory: Path,
) -> None:
    frequency = frequency_axis(representative_power.shape[-1], PITCH)
    extent = frequency_extent(frequency)
    reference = representative_power.max().item()
    rows = len(REPRESENTATIVE_OUTPUT_TILES)
    for scale in ("linear", "log"):
        fig, axes = plt.subplots(
            rows,
            3,
            figsize=(14, 4 * rows),
            squeeze=False,
            constrained_layout=True,
        )
        spectrum_image = None

        for row_index, output_coordinate in enumerate(
            REPRESENTATIVE_OUTPUT_TILES
        ):
            tile_index(output_coordinate, N // TILE)
            mask = mask_for_pair(
                FX,
                FY,
                REPRESENTATIVE_INPUT_TILE,
                output_coordinate,
                z,
            )
            filtered_power = representative_power * mask.abs().square()
            eta = retained_fraction(representative_power, mask)

            input_title = f"Input spectrum\n{REPRESENTATIVE_INPUT_TILE}"
            masked_title = f"Masked spectrum\neta = {eta:.4f}"
            if scale == "linear":
                spectrum_image = plot_linear_image(
                    axes[row_index, 0],
                    representative_power,
                    frequency,
                    reference,
                    title=input_title,
                )
            else:
                spectrum_image = plot_db_image(
                    axes[row_index, 0],
                    representative_power,
                    frequency,
                    reference,
                    DB_FLOOR,
                    title=input_title,
                )
            axes[row_index, 1].imshow(
                shifted_for_plot(mask),
                origin="lower",
                extent=extent,
                cmap="gray",
                vmin=0,
                vmax=1,
                aspect="equal",
                interpolation="nearest",
            )
            axes[row_index, 1].set_title(
                f"Band-limit amplitude weight\nto {output_coordinate}"
            )
            axes[row_index, 1].set_xlabel("fx [cycles/m]")
            axes[row_index, 1].set_ylabel("fy [cycles/m]")
            axes[row_index, 1].ticklabel_format(
                axis="both", style="sci", scilimits=(0, 0)
            )
            if scale == "linear":
                plot_linear_image(
                    axes[row_index, 2],
                    filtered_power,
                    frequency,
                    reference,
                    title=masked_title,
                )
            else:
                plot_db_image(
                    axes[row_index, 2],
                    filtered_power,
                    frequency,
                    reference,
                    DB_FLOOR,
                    title=masked_title,
                )

        colorbar = fig.colorbar(
            spectrum_image, ax=axes[:, (0, 2)], shrink=0.8
        )
        if scale == "linear":
            colorbar.set_label(
                "Normalized power [linear], input-tile maximum = 1"
            )
        else:
            colorbar.set_label(
                "Relative power [dB], input-tile maximum = 0 dB"
            )
        fig.suptitle(
            f"Shifted ASM band limit ({scale} scale) at {label}: "
            f"z={z:.4g} m, input tile={REPRESENTATIVE_INPUT_TILE}"
        )
        fig.savefig(
            output_directory / f"bandlimit_comparison_{label}_{scale}.png",
            dpi=180,
        )
        plt.close(fig)


def calculate_eta_matrix(
    powers: torch.Tensor,
    tile_list,
    FX: torch.Tensor,
    FY: torch.Tensor,
    z: float,
) -> np.ndarray:
    count = len(tile_list)
    eta = np.zeros((count, count), dtype=np.float64)
    for input_index, (input_row, input_column, _, _) in enumerate(tile_list):
        input_coordinate = (input_row, input_column)
        for output_index, (output_row, output_column, _, _) in enumerate(tile_list):
            mask = mask_for_pair(
                FX,
                FY,
                input_coordinate,
                (output_row, output_column),
                z,
            )
            eta[input_index, output_index] = retained_fraction(
                powers[input_index], mask
            )
    if not np.all((eta >= 0) & (eta <= 1)):
        raise RuntimeError("eta contains a value outside [0, 1]")
    return eta


def save_eta_heatmap(
    label: str,
    z: float,
    eta: np.ndarray,
    output_directory: Path,
) -> None:
    for scale in ("linear", "log"):
        fig, ax = plt.subplots(figsize=(8, 7))
        if scale == "linear":
            display_eta = eta
            vmin, vmax = 0, 1
            colorbar_label = "Retained spectral power fraction eta"
        else:
            display_eta = relative_db(eta, reference=1.0, floor_db=DB_FLOOR)
            vmin, vmax = DB_FLOOR, 0
            colorbar_label = "Retained spectral power [dB], eta = 1 is 0 dB"
        image = ax.imshow(
            display_eta,
            origin="upper",
            cmap="viridis",
            vmin=vmin,
            vmax=vmax,
        )
        ticks = np.arange(eta.shape[0])
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set_xlabel("Output tile index")
        ax.set_ylabel("Input tile index")
        ax.set_title(
            f"Spectral power retention eta ({scale} scale, "
            f"{label}, z={z:.4g} m)"
        )
        colorbar = fig.colorbar(image, ax=ax)
        colorbar.set_label(colorbar_label)
        fig.tight_layout()
        fig.savefig(
            output_directory / f"eta_heatmap_{label}_{scale}.png", dpi=180
        )
        plt.close(fig)


def append_summary_rows(
    rows: list[dict],
    label: str,
    z: float,
    eta: np.ndarray,
    input_total_powers: np.ndarray,
) -> None:
    for index, value in enumerate(eta.mean(axis=1)):
        rows.append(
            {"distance": label, "z_m": z, "metric": "input_mean", "index": index, "value": value}
        )
    for index, value in enumerate(eta.mean(axis=0)):
        rows.append(
            {"distance": label, "z_m": z, "metric": "output_mean", "index": index, "value": value}
        )

    rows.append(
        {"distance": label, "z_m": z, "metric": "overall_mean", "index": "", "value": eta.mean()}
    )
    total_power = input_total_powers.sum()
    weighted_mean = (
        np.average(eta.mean(axis=1), weights=input_total_powers)
        if total_power > 0
        else 0.0
    )
    rows.append(
        {"distance": label, "z_m": z, "metric": "power_weighted_overall_mean", "index": "", "value": weighted_mean}
    )


def save_summary(rows: list[dict], output_directory: Path) -> None:
    with (output_directory / "eta_summary.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file, fieldnames=("distance", "z_m", "metric", "index", "value")
        )
        writer.writeheader()
        writer.writerows(rows)


def save_parameters(output_directory: Path, *, fft_size: int) -> None:
    parameters = {
        "N": N,
        "TILE": TILE,
        "tiles_per_axis": N // TILE,
        "tile_count": (N // TILE) ** 2,
        "PITCH_m": PITCH,
        "WAVELENGTH_m": WAVELENGTH,
        "PAD_FACTOR": PAD_FACTOR,
        "FFT_SIZE": fft_size,
        "DISTANCES_m": DISTANCES,
        "REPRESENTATIVE_INPUT_TILE_zero_based": REPRESENTATIVE_INPUT_TILE,
        "REPRESENTATIVE_OUTPUT_TILES_zero_based": REPRESENTATIVE_OUTPUT_TILES,
        "DB_FLOOR": DB_FLOOR,
        "plot_scales": {
            "*_linear.png": "linear power normalized to the reference stated on each colorbar",
            "*_log.png": (
                "10*log10(power/reference), maximum = 0 dB, "
                f"display floor = {DB_FLOOR} dB"
            ),
            "eta_heatmap_*_linear.png": "retained-power fraction from 0 to 1",
            "eta_heatmap_*_log.png": (
                "10*log10(eta), eta = 1 is 0 dB, "
                f"display floor = {DB_FLOOR} dB"
            ),
        },
        "frequency_unit": "cycles/m",
        "amplitude_path": str(AMPLITUDE_PATH),
        "phase_path": str(PHASE_PATH),
        "device": DEVICE,
        "zero_power_eta": 0.0,
    }
    with (output_directory / "parameters.json").open("w", encoding="utf-8") as file:
        json.dump(parameters, file, indent=2, ensure_ascii=False)


def validate_settings() -> None:
    if N <= 0 or TILE <= 0 or N % TILE != 0:
        raise ValueError("N must be positive and divisible by TILE")
    if not isinstance(PAD_FACTOR, int) or PAD_FACTOR < 1:
        raise ValueError("PAD_FACTOR must be an integer >= 1")
    if PITCH <= 0 or WAVELENGTH <= 0:
        raise ValueError("PITCH and WAVELENGTH must be positive")
    if not DISTANCES or any(z <= 0 for z in DISTANCES.values()):
        raise ValueError("DISTANCES must contain positive propagation distances")
    if DB_FLOOR >= 0:
        raise ValueError("DB_FLOOR must be negative")
    tiles_per_axis = N // TILE
    tile_index(REPRESENTATIVE_INPUT_TILE, tiles_per_axis)
    for coordinate in REPRESENTATIVE_OUTPUT_TILES:
        tile_index(coordinate, tiles_per_axis)


def main() -> None:
    validate_settings()
    output_directory = get_output_directory(PROJECT_ROOT, __file__)
    field = load_input_field(
        AMPLITUDE_PATH,
        PHASE_PATH,
        size=N,
        device=DEVICE,
    )
    tile_list = tiles()
    _, powers = tile_spectra(field, tile_list, pad_factor=PAD_FACTOR)
    fft_size = PAD_FACTOR * TILE
    if powers.shape != (len(tile_list), fft_size, fft_size):
        raise RuntimeError(f"Unexpected tile power shape: {tuple(powers.shape)}")

    FX, FY = shifted_asm_frequency_grid(fft_size, PITCH, device=field.device)
    save_slm_spectrum(field, output_directory)
    save_tile_spectra(powers, tile_list, output_directory)
    save_representative_spectrum(powers, output_directory)

    representative_index = tile_index(REPRESENTATIVE_INPUT_TILE, N // TILE)
    input_total_powers = powers.sum(dim=(-2, -1)).detach().cpu().numpy()
    summary_rows = []
    for label, z in DISTANCES.items():
        save_bandlimit_comparison(
            label,
            z,
            powers[representative_index],
            FX,
            FY,
            output_directory,
        )
        eta = calculate_eta_matrix(powers, tile_list, FX, FY, z)
        expected_shape = (len(tile_list), len(tile_list))
        if eta.shape != expected_shape:
            raise RuntimeError(f"Expected eta shape {expected_shape}, got {eta.shape}")
        np.save(output_directory / f"eta_matrix_{label}.npy", eta)
        save_eta_heatmap(label, z, eta, output_directory)
        append_summary_rows(
            summary_rows, label, z, eta, input_total_powers
        )
        print(
            f"{label}: eta min={eta.min():.6f}, max={eta.max():.6f}, "
            f"mean={eta.mean():.6f}",
            flush=True,
        )

    save_summary(summary_rows, output_directory)
    save_parameters(output_directory, fft_size=fft_size)
    print(f"Saved spectrum analysis to: {output_directory}")


if __name__ == "__main__":
    main()
