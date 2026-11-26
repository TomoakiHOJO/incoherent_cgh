"""Load inputs, call patch CGH solvers and save experiment artifacts."""

from __future__ import annotations

import random
from pathlib import Path
from types import SimpleNamespace
from typing import Callable

from optics._tile_adjoint_fft import TileAdjointFFT
from optics.coherent_inverse import optimize_manual_patch, optimize_single_patch, optimize_two_plane_patches
from optics.experiment_utils import coherent_adam_uses_fused
from optics.image_utils import load_target_intensity
from optics.patch_sampling import sample_inside_patch, sample_overlapping_patch
from optics.shifted_asm_patch import ShiftedASMPatchPropagator
from optics.tiled_shifted_asm_sequential import SequentialTiledShiftedAngularSpectrum
from utils.coherent_patch_results import save_single_patch_results, save_two_plane_patch_results


def run_single_patch(
    settings,
    *,
    patch_sampler: Callable[[int, int, random.Random], tuple[int, int]] | None = None,
    allow_partial: bool = False,
    extra_run_config: dict | None = None,
    optimizer=None,
    gradient_mode: str = "direct",
) -> None:
    """Create propagators, run stochastic optimization, and save results."""
    if settings.N % settings.TILE_SIZE != 0:
        raise ValueError("TILE_SIZE must divide N")
    if settings.PATCH_SIZE != settings.TILE_SIZE:
        raise ValueError("only PATCH_SIZE == TILE_SIZE is supported")
    target_intensity = load_target_intensity(
        settings.TARGET_IMAGE_PATH,
        settings.N,
        settings.DEVICE,
        channel="red",
        normalization=None,
    )
    patch_propagation = ShiftedASMPatchPropagator(
        field_size=settings.N,
        tile_size=settings.TILE_SIZE,
        patch_size=settings.PATCH_SIZE,
        wavelength=settings.WAVELENGTH,
        z=settings.Z,
        pitch=settings.PITCH,
        pad_factor=settings.PAD_FACTOR,
        bandlimit=settings.BANDLIMIT,
        mask_type=settings.MASK_TYPE,
        boundary_weight=settings.BOUNDARY_WEIGHT,
        mask_delta_pixels=settings.MASK_DELTA_PIXELS,
        nyquist_average=settings.NYQUIST_AVERAGE,
        allow_partial=allow_partial,
    ).to(settings.DEVICE)
    full_propagation = SequentialTiledShiftedAngularSpectrum(
        field_size=settings.N,
        tile_size=settings.TILE_SIZE,
        wavelength=settings.WAVELENGTH,
        z=settings.Z,
        pitch=settings.PITCH,
        pad_factor=settings.PAD_FACTOR,
        bandlimit=settings.BANDLIMIT,
        mask_type=settings.MASK_TYPE,
        boundary_weight=settings.BOUNDARY_WEIGHT,
        mask_delta_pixels=settings.MASK_DELTA_PIXELS,
        nyquist_average=settings.NYQUIST_AVERAGE,
    ).to(settings.DEVICE)

    optimize = optimize_single_patch if optimizer is None else optimizer
    results = optimize(
        settings,
        target_intensity,
        patch_propagation,
        full_propagation,
        patch_sampler=patch_sampler,
        allow_partial=allow_partial,
        gradient_mode=gradient_mode,
    )
    save_single_patch_results(
        settings,
        results[0],
        results[1],
        target_intensity,
        results[4],
        results[5],
        results[2],
        results[3],
        extra_run_config={
            **(extra_run_config or {}),
            "gradient_mode": gradient_mode,
            "adam_fused": coherent_adam_uses_fused(gradient_mode, settings.DEVICE),
            "transfer_phase_dtype": "float32" if gradient_mode in ("memory", "speed") else "float64",
            "patch_mask_calculation_dtype": "float32" if gradient_mode in ("memory", "speed") else "float64",
            "adjoint_fft_backend": TileAdjointFFT.backend(settings.DEVICE) if gradient_mode == "memory" else None,
        },
    )
    print(f"Saved results to: {settings.OUTPUT_DIR.resolve()}")


def run_two_plane_patches(
    settings,
    *,
    patch_sampler: Callable[[int, int, random.Random], tuple[int, int]] | None = None,
    allow_partial: bool = False,
    extra_run_config: dict | None = None,
    optimizer=None,
) -> None:
    """Build two propagation distances and run the shared patch workflow."""
    if settings.N % settings.TILE_SIZE != 0:
        raise ValueError("TILE_SIZE must divide N")
    if settings.PATCH_SIZE != settings.TILE_SIZE:
        raise ValueError("only PATCH_SIZE == TILE_SIZE is supported")
    targets = {
        label: load_target_intensity(path, settings.N, settings.DEVICE, channel="red", normalization=None)
        for label, path in (("A", settings.TARGET_IMAGE_PATH_A), ("B", settings.TARGET_IMAGE_PATH_B))
    }
    patch_propagations = {}
    full_propagations = {}
    for label, distance in (("A", settings.Z_A), ("B", settings.Z_B)):
        options = dict(
            field_size=settings.N, tile_size=settings.TILE_SIZE, wavelength=settings.WAVELENGTH,
            z=distance, pitch=settings.PITCH, pad_factor=settings.PAD_FACTOR,
            bandlimit=settings.BANDLIMIT, mask_type=settings.MASK_TYPE,
            boundary_weight=settings.BOUNDARY_WEIGHT, mask_delta_pixels=settings.MASK_DELTA_PIXELS,
            nyquist_average=settings.NYQUIST_AVERAGE,
        )
        patch_propagations[label] = ShiftedASMPatchPropagator(
            patch_size=settings.PATCH_SIZE, allow_partial=allow_partial, **options
        ).to(settings.DEVICE)
        full_propagations[label] = SequentialTiledShiftedAngularSpectrum(**options).to(settings.DEVICE)
    optimize = optimize_two_plane_patches if optimizer is None else optimizer
    results = optimize(
        settings,
        targets, patch_propagations, full_propagations,
        patch_sampler=patch_sampler, allow_partial=allow_partial,
    )
    save_two_plane_patch_results(
        settings,
        results[0], results[1], targets, results[4], results[5], results[2], results[3],
        extra_run_config=extra_run_config,
    )
    print(f"Saved results to: {settings.OUTPUT_DIR.resolve()}")


def run_manual_patch(
    settings,
    *, patch_sampler=sample_inside_patch,
) -> None:
    """Run random-position patch optimization with manual gradients."""
    if settings.N % settings.TILE_SIZE != 0 or settings.PATCH_SIZE != settings.TILE_SIZE:
        raise ValueError("TILE_SIZE must divide N and equal PATCH_SIZE")
    target_intensity = load_target_intensity(
        settings.TARGET_IMAGE_PATH,
        settings.N,
        settings.DEVICE,
        channel="red",
        normalization=None,
    )
    patch_propagation = ShiftedASMPatchPropagator(
        settings.N, settings.TILE_SIZE, settings.PATCH_SIZE, settings.WAVELENGTH, settings.Z, settings.PITCH,
        settings.PAD_FACTOR, settings.BANDLIMIT,
        mask_type=settings.MASK_TYPE, boundary_weight=settings.BOUNDARY_WEIGHT,
        mask_delta_pixels=settings.MASK_DELTA_PIXELS,
        nyquist_average=settings.NYQUIST_AVERAGE,
    ).to(settings.DEVICE)
    full_propagation = SequentialTiledShiftedAngularSpectrum(
        settings.N, settings.TILE_SIZE, settings.WAVELENGTH, settings.Z, settings.PITCH, settings.PAD_FACTOR, settings.BANDLIMIT,
        mask_type=settings.MASK_TYPE, boundary_weight=settings.BOUNDARY_WEIGHT,
        mask_delta_pixels=settings.MASK_DELTA_PIXELS,
        nyquist_average=settings.NYQUIST_AVERAGE,
    ).to(settings.DEVICE)
    results = optimize_manual_patch(
        settings, target_intensity, patch_propagation, full_propagation,
        patch_sampler=patch_sampler,
    )
    save_single_patch_results(
        settings,
        results[0], results[1], target_intensity, results[4], results[5],
        results[2], results[3],
    )
    print(f"Saved results to: {settings.OUTPUT_DIR.resolve()}")


def partial_patch_metadata(field_size, patch_size):
    return {
        "patch_sampling": "uniform independent integer origins including partial target overlap",
        "allow_partial_patches": True,
        "patch_origin_min_inclusive": [1 - patch_size, 1 - patch_size],
        "patch_origin_max_inclusive": [field_size - 1, field_size - 1],
        "patch_loss_reduction": "sum_over_target_overlap / patch_size**2",
        "patch_loss_denominator": patch_size**2,
        "outside_target_in_loss": False,
        "per_pixel_inclusion_probability": (patch_size / (field_size + patch_size - 1))**2,
    }


def settings_for_saved_patch(config, output, *, initial_phase, mask_delta_pixels, steps, seed):
    """Replay a saved patch study with explicit initialization and mask overrides."""
    return SimpleNamespace(
        DEVICE="cpu", N=config["n"], TILE_SIZE=config["tile_size"], PATCH_SIZE=config["patch_size"],
        PITCH=config["pitch_metres"], WAVELENGTH=config["wavelength_metres"], Z=config["distance_metres"],
        PAD_FACTOR=config["pad_factor"], BANDLIMIT=config["bandlimit"], MASK_TYPE="soft",
        BOUNDARY_WEIGHT=0.5, MASK_DELTA_PIXELS=mask_delta_pixels, NYQUIST_AVERAGE=True,
        NUM_ITERS=steps, LR=config["learning_rate"], USE_LEARNING_RATE_SCHEDULE=config["use_learning_rate_schedule"],
        SEED=seed, INITIAL_PHASE=initial_phase, FULL_EVAL_INTERVAL=config["full_evaluation_interval"],
        TARGET_IMAGE_PATH=Path(config["target_image_path"]), OUTPUT_DIR=output,
        PATCH_SAMPLING_DESCRIPTION="uniform independent integer top/left origins",
    )


def run_partial_patch_replay(settings, *, optimizer=None):
    """Run the partial-patch geometry used by the saved-study controls."""
    run_single_patch(
        settings, patch_sampler=sample_overlapping_patch, allow_partial=True,
        extra_run_config=partial_patch_metadata(settings.N, settings.PATCH_SIZE),
        optimizer=optimizer,
    )
