"""Grid-aligned patch CGH optimization with a manual adjoint."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from optics.experiment_utils import get_output_directory
from optics.patch_sampling import sample_grid_patch as select_patch
from utils.coherent_patch_runs import run_manual_patch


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


def main():
    settings = SimpleNamespace(**{name: value for name, value in globals().items() if name.isupper()})
    settings.INITIAL_PHASE = "zero"
    settings.PATCH_SAMPLING_DESCRIPTION = "uniform selection from non-overlapping grid-aligned output tiles"
    run_manual_patch(settings, patch_sampler=select_patch)


if __name__ == "__main__":
    main()
