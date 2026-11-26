"""Optimize a two-plane CGH using shared or independent patch origins."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from optics.experiment_utils import get_output_directory
from optics.coherent_inverse import optimize_two_plane_patches
from optics.patch_sampling import sample_inside_patch as select_random_patch
from utils.coherent_patch_runs import run_two_plane_patches


# User-editable settings, matching inverseAwithtile_random_patch.py.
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
MASK_TYPE = "hard"  # "hard", "soft", or "inward"
BOUNDARY_WEIGHT = 1  # hard only: 0, 0.5, or 1
MASK_DELTA_PIXELS = 16.0
NYQUIST_AVERAGE = False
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
PATCH_SAMPLING_DESCRIPTION = "uniform independent integer top/left origins"
PLANE_LABELS = ("A", "B")


def optimize(targets, patch_propagations, full_propagations, *,
             patch_sampler=None, allow_partial=False):
    return optimize_two_plane_patches(
        SimpleNamespace(**{name: value for name, value in globals().items() if name.isupper()}), targets, patch_propagations, full_propagations,
        patch_sampler=select_random_patch if patch_sampler is None else patch_sampler,
        allow_partial=allow_partial,
    )


def main(*, patch_sampler=None, allow_partial=False, extra_run_config=None):
    run_two_plane_patches(
        SimpleNamespace(**{name: value for name, value in globals().items() if name.isupper()}),
        patch_sampler=select_random_patch if patch_sampler is None else patch_sampler,
        allow_partial=allow_partial, extra_run_config=extra_run_config,
    )


if __name__ == "__main__":
    main()
