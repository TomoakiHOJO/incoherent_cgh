"""Optimize a two-plane CGH using shared or independent grid-aligned patches."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from optics.experiment_utils import get_output_directory
from optics.patch_sampling import sample_grid_patch as select_fixed_tile_patch
from utils.coherent_patch_runs import run_two_plane_patches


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


def main():
    settings = SimpleNamespace(**{name: value for name, value in globals().items() if name.isupper()})
    settings.PATCH_SAMPLING_DESCRIPTION = "uniform independent integer top/left origins"
    run_two_plane_patches(
        settings, patch_sampler=select_fixed_tile_patch,
        extra_run_config={"patch_sampling": "uniform selection from non-overlapping grid-aligned output tiles"},
    )


if __name__ == "__main__":
    main()
