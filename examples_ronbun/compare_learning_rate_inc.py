import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from example_inc.inverse_sampled_shifted_asm import parse_args
from optics.incoherent_experiment import run_inverse
from optics.experiment_utils import get_output_directory


# -----------------------------------------------------------------------------
# 1. 計算条件
# -----------------------------------------------------------------------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

METHOD = "ASM"  # "ASM" or "C"

N = 256
TILE_SIZE = 64

PITCH = 10e-6
WAVELENGTH = 633e-9

ZH = 0.03
Z1 = 0.05

PAD_FACTOR = 2
REFERENCE_PAD_FACTOR = 2

BANDLIMIT = True
MASK_TYPE = "soft"
MASK_DELTA_PIXELS = TILE_SIZE / 4
NYQUIST_AVERAGE = True

NUM_ITERS = 2000

LR_AMPLITUDE = 0.05
LR_PHASE = 0.05
LR_SCHEDULE = "fixed"  # "fixed" or "cosine"

TRAIN_WAVEFRONTS = 30
EVAL_WAVEFRONTS = 300

TRAIN_BATCH_SIZE = 1
EVAL_BATCH_SIZE = 1
FULL_EVAL_INTERVAL = 100

INITIAL_AMPLITUDE = 1.0
AMPLITUDE_MAX = 4.0
INITIAL_PHASE = "random"

SEED = 42
GRADIENT_MODE = "recompute"

TARGET_IMAGE_PATH = (
    PROJECT_ROOT / "data" / "targets" / "pepper.tiff"
)


# -----------------------------------------------------------------------------
# 2. 伝播方式
# -----------------------------------------------------------------------------
if METHOD == "ASM":
    METHOD_ZH = "asm"
    METHOD_Z1 = "asm"

elif METHOD == "C":
    METHOD_ZH = "shifted"
    METHOD_Z1 = "sampled_shifted"

else:
    raise ValueError(f"Unknown method: {METHOD}")


# -----------------------------------------------------------------------------
# 3. 出力先
# -----------------------------------------------------------------------------
OUTPUT_DIR = get_output_directory(
    PROJECT_ROOT,
    __file__,
    output_root="outputs/examples_ronbun",
)

OUTPUT_DIR = (
    OUTPUT_DIR
    / METHOD
    / f"{LR_SCHEDULE}_lr_a{LR_AMPLITUDE:g}_p{LR_PHASE:g}"
)


# -----------------------------------------------------------------------------
# 4. 実験条件を既存のparserに渡す
# -----------------------------------------------------------------------------
argv = [
    "--device", DEVICE,
    "--size", str(N),
    "--tile-size", str(TILE_SIZE),

    "--pitch", str(PITCH),
    "--wavelength", str(WAVELENGTH),
    "--zh", str(ZH),
    "--z1", str(Z1),

    "--method-zh", METHOD_ZH,
    "--method-z1", METHOD_Z1,

    "--pad-factor", str(PAD_FACTOR),
    "--reference-pad-factor", str(REFERENCE_PAD_FACTOR),

    "--bandlimit" if BANDLIMIT else "--no-bandlimit",
    "--mask-type", MASK_TYPE,
    "--mask-delta-pixels", str(MASK_DELTA_PIXELS),
    "--nyquist-average" if NYQUIST_AVERAGE
    else "--no-nyquist-average",

    "--steps", str(NUM_ITERS),

    "--lr-amplitude", str(LR_AMPLITUDE),
    "--lr-phase", str(LR_PHASE),
    "--lr-schedule", LR_SCHEDULE,

    "--train-wavefronts", str(TRAIN_WAVEFRONTS),
    "--eval-wavefronts", str(EVAL_WAVEFRONTS),
    "--train-batch-size", str(TRAIN_BATCH_SIZE),
    "--eval-batch-size", str(EVAL_BATCH_SIZE),

    "--full-eval-interval", str(FULL_EVAL_INTERVAL),

    "--initial-amplitude", str(INITIAL_AMPLITUDE),
    "--amplitude-max", str(AMPLITUDE_MAX),
    "--initial-phase", INITIAL_PHASE,

    "--gradient-mode", GRADIENT_MODE,
    "--wavefront-generation", "full",

    "--seed", str(SEED),

    "--target", str(TARGET_IMAGE_PATH),
    "--channel", "red",

    "--output-dir", str(OUTPUT_DIR),
    "--log-every", "100",
]

if METHOD == "C":
    argv += [
        "--patch-sampling", "random_partial",
    ]


# -----------------------------------------------------------------------------
# 5. 実験実行
# -----------------------------------------------------------------------------
if __name__ == "__main__":

    args = parse_args(argv)

    run_inverse(
        args,
        PROJECT_ROOT,
        __file__,
    )