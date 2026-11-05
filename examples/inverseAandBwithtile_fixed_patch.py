"""Optimize a two-plane CGH using shared or independent grid-aligned patches."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from examples import inverseAandBwithtile_random_patch as experiment
from examples.inverseAwithtile_fixed_patch import select_fixed_tile_patch
from optics.experiment_utils import get_output_directory


# User-editable settings, matching inverseAwithtile_fixed_patch.py.
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
N = 256
TILE_SIZE = 64
PATCH_SIZE = 64
PITCH = 10e-6
WAVELENGTH = 633e-9
Z_A = 0.03
Z_B = 0.05
PAD_FACTOR = 2
BANDLIMIT = True
MASK_TYPE = "soft"  # "hard", "soft", or "inward"
BOUNDARY_WEIGHT = 0.5  # hard only: 0, 0.5, or 1
MASK_DELTA_PIXELS = 16.0
NYQUIST_AVERAGE = True
NUM_ITERS = 2000
LR = 0.02
USE_LEARNING_RATE_SCHEDULE = False
SEED = 42
INITIAL_PHASE = "zero"  # "random" or "zero"
FULL_EVAL_INTERVAL = 100
SHARED_PATCH_ORIGIN = True  # True: same position; False: sample each plane independently
TARGET_IMAGE_PATH_A = PROJECT_ROOT / "data" / "targets" / "pepper.tiff"
TARGET_IMAGE_PATH_B = PROJECT_ROOT / "data" / "targets" / "mandrill.tiff"
OUTPUT_DIR = get_output_directory(PROJECT_ROOT, __file__)


def main() -> None:
    """Apply local settings and reuse two-plane optimization and saving."""
    names = (
        "DEVICE", "N", "TILE_SIZE", "PATCH_SIZE", "PITCH", "WAVELENGTH",
        "Z_A", "Z_B", "PAD_FACTOR", "BANDLIMIT", "MASK_TYPE", "BOUNDARY_WEIGHT",
        "MASK_DELTA_PIXELS", "NYQUIST_AVERAGE", "NUM_ITERS", "LR",
        "USE_LEARNING_RATE_SCHEDULE", "SEED", "INITIAL_PHASE", "FULL_EVAL_INTERVAL",
        "SHARED_PATCH_ORIGIN",
        "TARGET_IMAGE_PATH_A", "TARGET_IMAGE_PATH_B", "OUTPUT_DIR",
    )
    previous = {name: getattr(experiment, name) for name in names}
    try:
        for name in names:
            setattr(experiment, name, globals()[name])
        experiment.main(
            patch_sampler=select_fixed_tile_patch,
            extra_run_config={
                "patch_sampling": "uniform selection from non-overlapping grid-aligned output tiles",
            },
        )
    finally:
        for name, value in previous.items():
            setattr(experiment, name, value)


if __name__ == "__main__":
    main()
