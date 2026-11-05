"""Grid-aligned patch CGH optimization with a manual adjoint."""

from __future__ import annotations

import random
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from optics.experiment_utils import get_output_directory
from examples import inverseAwithtile_random_patch_manual as experiment
from examples.inverseAwithtile_fixed_patch import select_fixed_tile_patch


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
MASK_TYPE = "hard"  # "hard", "soft", or "inward"
BOUNDARY_WEIGHT = 0.5  # hard only: 0, 0.5, or 1
MASK_DELTA_PIXELS = 16.0  # soft/inward half width in gradient/pitch units
NYQUIST_AVERAGE = False  # opt in to averaging +/- Nyquist endpoints
NUM_ITERS = 2000
LR = 0.05
USE_LEARNING_RATE_SCHEDULE = True
SEED = 42
FULL_EVAL_INTERVAL = 100
TARGET_IMAGE_PATH = PROJECT_ROOT / "data" / "targets" / "pepper.tiff"
OUTPUT_DIR = get_output_directory(PROJECT_ROOT, __file__)


def select_patch(
    field_size: int,
    patch_size: int,
    generator: random.Random,
) -> tuple[int, int]:
    """Uniformly select one grid-aligned output tile."""
    return select_fixed_tile_patch(field_size, patch_size, generator)


def main() -> None:
    """Apply fixed-grid settings and run manual-adjoint optimization."""
    for name in (
        "DEVICE", "N", "TILE_SIZE", "PATCH_SIZE", "PITCH",
        "WAVELENGTH", "Z", "PAD_FACTOR", "BANDLIMIT",
        "MASK_TYPE", "BOUNDARY_WEIGHT", "MASK_DELTA_PIXELS", "NUM_ITERS",
        "NYQUIST_AVERAGE",
        "LR", "USE_LEARNING_RATE_SCHEDULE", "SEED",
        "FULL_EVAL_INTERVAL", "TARGET_IMAGE_PATH", "OUTPUT_DIR",
    ):
        setattr(experiment, name, globals()[name])
    experiment.select_patch = select_patch
    experiment.PATCH_SAMPLING_DESCRIPTION = (
        "uniform selection from non-overlapping grid-aligned output tiles"
    )
    experiment.main()


if __name__ == "__main__":
    main()
