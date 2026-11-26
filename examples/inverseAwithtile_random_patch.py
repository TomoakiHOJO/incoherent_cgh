"""Optimize a CGH from one randomly positioned output patch per step."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from optics.experiment_utils import get_output_directory
from optics.coherent_inverse import (
    GRADIENT_MODES, configured_learning_rate as _configured_learning_rate,
    evaluate_full_field, learning_rate_for_iteration, optimize_single_patch,
)
from optics.image_utils import overlapping_patch_mse
from optics.patch_sampling import sample_inside_patch as select_random_patch
from optics.phase_utils import make_initial_phase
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
MASK_TYPE = "hard"  # "hard", "soft", or "inward"
BOUNDARY_WEIGHT = 1  # hard only: 0, 0.5, or 1
MASK_DELTA_PIXELS = 16.0  # soft/inward half width in gradient/pitch units
NYQUIST_AVERAGE = False  # opt in to averaging +/- Nyquist endpoints

NUM_ITERS = 2000
LR = 0.02
USE_LEARNING_RATE_SCHEDULE = False
SEED = 42
INITIAL_PHASE = "zero"  # "random" or "zero"
FULL_EVAL_INTERVAL = 100

TARGET_IMAGE_PATH = PROJECT_ROOT / "data" / "targets" / "pepper.tiff"
OUTPUT_DIR = get_output_directory(PROJECT_ROOT, __file__)
PATCH_SAMPLING_DESCRIPTION = (
    "uniform independent integer top/left origins"
)


def configured_learning_rate(iteration):
    return _configured_learning_rate(iteration, LR, USE_LEARNING_RATE_SCHEDULE)


def optimize(target_intensity, patch_propagation, full_propagation, *,
             patch_sampler=None, allow_partial=False, gradient_mode="direct"):
    return optimize_single_patch(
        SimpleNamespace(**{name: value for name, value in globals().items() if name.isupper()}), target_intensity, patch_propagation, full_propagation,
        patch_sampler=select_random_patch if patch_sampler is None else patch_sampler,
        allow_partial=allow_partial, gradient_mode=gradient_mode,
    )


def main(*, patch_sampler=None, allow_partial=False, extra_run_config=None, gradient_mode="direct"):
    run_single_patch(
        SimpleNamespace(**{name: value for name, value in globals().items() if name.isupper()}),
        patch_sampler=select_random_patch if patch_sampler is None else patch_sampler,
        allow_partial=allow_partial, extra_run_config=extra_run_config, gradient_mode=gradient_mode,
    )


if __name__ == "__main__":
    main()
