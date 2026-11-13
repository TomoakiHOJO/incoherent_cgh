"""Uniform pixel coverage using random patches that may extend past the target.

For N=256, PATCH_SIZE=64, each origin coordinate is uniform in [-63,255].
Only the target overlap contributes to the loss, with fixed denominator 64**2.
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from optics.experiment_utils import get_output_directory
from examples import inverseAwithtile_random_patch as experiment


# User-editable settings, matching the current random_patch example.
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
N = 256
TILE_SIZE = 64
PATCH_SIZE = 64
PITCH = 10e-6
WAVELENGTH = 633e-9
Z = 0.03
PAD_FACTOR = 2
BANDLIMIT = True
MASK_TYPE = "soft"  # "hard", "soft", or "inward"
BOUNDARY_WEIGHT = 0.5  # hard only: 0, 0.5, or 1
MASK_DELTA_PIXELS = 16.0
NYQUIST_AVERAGE = True  # opt in to averaging +/- Nyquist endpoints
NUM_ITERS = 2000
LR = 0.02
USE_LEARNING_RATE_SCHEDULE = False
SEED = 42
INITIAL_PHASE = "random"  # "random" or "zero"
FULL_EVAL_INTERVAL = 100
TARGET_IMAGE_PATH = PROJECT_ROOT / "data" / "targets" / "pepper.tiff"
OUTPUT_DIR = get_output_directory(PROJECT_ROOT, __file__)


def select_random_patch(
    field_size: int,
    patch_size: int,
    generator: random.Random,
) -> tuple[int, int]:
    """Uniformly select an integer origin with at least one valid pixel."""
    if patch_size <= 0 or patch_size > field_size:
        raise ValueError("patch_size must be in [1, field_size]")
    minimum, maximum = 1 - patch_size, field_size - 1
    return (generator.randint(minimum, maximum),
            generator.randint(minimum, maximum))


def main(*, gradient_mode: str = "direct") -> None:
    """Reuse the original workflow and restore its settings after this run."""
    names = (
        "DEVICE", "N", "TILE_SIZE", "PATCH_SIZE", "PITCH", "WAVELENGTH", "Z",
        "PAD_FACTOR", "BANDLIMIT", "MASK_TYPE", "BOUNDARY_WEIGHT", "MASK_DELTA_PIXELS",
        "NYQUIST_AVERAGE",
        "NUM_ITERS", "LR", "USE_LEARNING_RATE_SCHEDULE", "SEED", "INITIAL_PHASE",
        "FULL_EVAL_INTERVAL", "TARGET_IMAGE_PATH", "OUTPUT_DIR",
    )
    previous = {name: getattr(experiment, name) for name in names}
    try:
        for name in names:
            setattr(experiment, name, globals()[name])
        experiment.main(
            patch_sampler=select_random_patch,
            allow_partial=True,
            gradient_mode=gradient_mode,
            extra_run_config={
                "patch_sampling": "uniform independent integer origins including partial target overlap",
                "allow_partial_patches": True,
                "patch_origin_min_inclusive": [1-PATCH_SIZE, 1-PATCH_SIZE],
                "patch_origin_max_inclusive": [N-1, N-1],
                "patch_loss_reduction": "sum_over_target_overlap / patch_size**2",
                "patch_loss_denominator": PATCH_SIZE**2,
                "outside_target_in_loss": False,
                "per_pixel_inclusion_probability": (PATCH_SIZE/(N+PATCH_SIZE-1))**2,
            },
        )
    finally:
        for name, value in previous.items():
            setattr(experiment, name, value)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gradient-mode", choices=("direct", "recompute", "recompute-base-cache"), default="direct",
                        help="recompute processes one tile graph at a time; recompute-base-cache also reuses H0")
    main(gradient_mode=parser.parse_args().gradient_mode)
