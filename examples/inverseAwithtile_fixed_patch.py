"""Optimize a CGH using one randomly selected grid-aligned patch per step."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from optics.experiment_utils import get_output_directory
from optics.patch_sampling import sample_grid_patch as select_fixed_tile_patch
from utils.coherent_patch_runs import run_single_patch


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


def main():
    settings = SimpleNamespace(**{name: value for name, value in globals().items() if name.isupper()})
    settings.PATCH_SAMPLING_DESCRIPTION = "uniform selection from non-overlapping grid-aligned output tiles"
    run_single_patch(settings, patch_sampler=select_fixed_tile_patch)


if __name__ == "__main__":
    main()
