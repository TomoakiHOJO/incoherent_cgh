"""Uniform pixel coverage using random patches that may extend past the target.

For N=256, PATCH_SIZE=64, each origin coordinate is uniform in [-63,255].
Only the target overlap contributes to the loss, with fixed denominator 64**2.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from optics.coherent_inverse import GRADIENT_MODES
from optics.experiment_utils import get_output_directory
from optics.patch_sampling import sample_overlapping_patch as select_random_patch
from utils.coherent_patch_runs import partial_patch_metadata, run_single_patch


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


def main(*, gradient_mode="direct"):
    settings = SimpleNamespace(**{name: value for name, value in globals().items() if name.isupper()})
    settings.PATCH_SAMPLING_DESCRIPTION = "uniform independent integer top/left origins"
    run_single_patch(
        settings, patch_sampler=select_random_patch, allow_partial=True,
        extra_run_config=partial_patch_metadata(N, PATCH_SIZE), gradient_mode=gradient_mode,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--gradient-mode", choices=GRADIENT_MODES, default="direct",
        help="memory: tile adjoint with H0 only; speed: direct autograd with cached transfers",
    )
    main(gradient_mode=parser.parse_args().gradient_mode)
