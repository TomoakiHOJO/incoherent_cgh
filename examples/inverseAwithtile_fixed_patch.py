"""Optimize a CGH using one randomly selected grid-aligned patch per step."""

from __future__ import annotations

import random
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from optics.experiment_utils import get_output_directory
from examples import inverseAwithtile_random_patch as experiment


# User-editable experiment settings for VS Code Code Runner.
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
BOUNDARY_WEIGHT = 1/2  # hard only: 0, 0.5, or 1
MASK_DELTA_PIXELS = 16.0  # soft/inward half width in gradient/pitch units
NYQUIST_AVERAGE = True  # opt in to averaging +/- Nyquist endpoints

NUM_ITERS = 2000
LR = 0.02
USE_LEARNING_RATE_SCHEDULE = False
SEED = 42
INITIAL_PHASE = "zero"  # "random" or "zero"
FULL_EVAL_INTERVAL = 100

TARGET_IMAGE_PATH = PROJECT_ROOT / "data" / "targets" / "pepper.tiff"
OUTPUT_DIR = get_output_directory(PROJECT_ROOT, __file__)


def select_fixed_tile_patch(
    field_size: int,
    patch_size: int,
    generator: random.Random,
) -> tuple[int, int]:
    """Uniformly select one non-overlapping grid-aligned output tile."""
    if patch_size <= 0 or field_size % patch_size != 0:
        raise ValueError("patch_size must be positive and divide field_size")
    tiles_per_axis = field_size // patch_size
    tile_index = generator.randrange(tiles_per_axis**2)
    tile_row, tile_column = divmod(tile_index, tiles_per_axis)
    return tile_row * patch_size, tile_column * patch_size


def main() -> None:
    """Apply local settings and run the shared patch optimization workflow."""
    for name in (
        "DEVICE",
        "N",
        "TILE_SIZE",
        "PATCH_SIZE",
        "PITCH",
        "WAVELENGTH",
        "Z",
        "PAD_FACTOR",
        "BANDLIMIT",
        "MASK_TYPE",
        "BOUNDARY_WEIGHT",
        "MASK_DELTA_PIXELS",
        "NYQUIST_AVERAGE",
        "NUM_ITERS",
        "LR",
        "USE_LEARNING_RATE_SCHEDULE",
        "SEED",
        "INITIAL_PHASE",
        "FULL_EVAL_INTERVAL",
        "TARGET_IMAGE_PATH",
        "OUTPUT_DIR",
    ):
        setattr(experiment, name, globals()[name])
    experiment.select_random_patch = select_fixed_tile_patch
    experiment.PATCH_SAMPLING_DESCRIPTION = (
        "uniform selection from non-overlapping grid-aligned output tiles"
    )
    experiment.main()


if __name__ == "__main__":
    main()
