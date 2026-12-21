"""Compare independent random and pair-balanced masks with the all-pairs loss."""

import argparse
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from example_inc import study_phase_tile_proposals as masks_study
from example_inc.study_shifted_thinning import REFERENCE, SEEDS, objective, setup, train_case
from optics.incoherent import random_wavefronts_on_device


SAMPLING_METHODS = ("random", "balanced")
WAVEFRONT_COUNTS = (2 * masks_study.GROUP_SIZE, 4 * masks_study.GROUP_SIZE)


def train_variant(args, output, sampling):
    run = argparse.Namespace(**vars(args))
    run.output = output / sampling
    run.lr_schedule = "fixed"
    run.amplitude_batch = 1
    m = run.train_wavefronts
    group_size = masks_study.GROUP_SIZE
    groups = m // group_size
    retained = masks_study.RETAINED
    case, loss_name = "phase_only", "u"
    options = dict(
        variant=f"{sampling}_pairs_u", conditions={case: [masks_study.TILES, retained]},
        objectives=[loss_name], amplitude_correction="none", product_groups=None,
        forward_phase_tiles=retained, backward_phase_tiles=retained,
        phase_mask_sampling=sampling, residual_pairs="all off-diagonal wavefront pairs",
    )
    if sampling == "balanced":
        options["balanced_mask_groups"] = [group_size] * groups

    def balanced_backward(model, amplitude, phase, waves, target, rng, _other_rng):
        phase_ids = [mask for _ in range(groups) for mask in masks_study.balanced_masks(rng)]
        loss = objective(model, amplitude, phase, waves, target, (None, phase_ids), loss_name,
                         amplitude_batch=run.amplitude_batch, wave_batch=run.wave_batch)
        loss.backward()
        return loss

    print(f"{sampling}: M={m}, {run.steps} updates", flush=True)
    run.output.mkdir(exist_ok=True)
    target = setup(run, experiment_options=options,
                   extra_sources=(Path(__file__).resolve(), Path(masks_study.__file__).resolve()))
    evaluation_rng = torch.Generator(device=run.device).manual_seed(SEEDS["evaluation"])
    evaluation = random_wavefronts_on_device(300, target.shape[0], evaluation_rng, run.device)
    train_case(run, case, loss_name, target, evaluation, budget=run.steps, wavefronts=m,
               loss_backward=balanced_backward if sampling == "balanced" else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--train-wavefronts", type=int, choices=WAVEFRONT_COUNTS, default=WAVEFRONT_COUNTS[0])
    parser.add_argument("--sampling", choices=SAMPLING_METHODS, action="append",
                        help="By default run both sampling methods. Repeat to select both explicitly.")
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--target", type=Path, default=REFERENCE / "target.npy")
    parser.add_argument("--device", type=torch.device, default=torch.device("cuda"))
    parser.add_argument("--wave-batch", type=int, default=2)
    parser.add_argument("--fft-batch", type=int, default=16)
    parser.add_argument("--eval-batch", type=int, default=30)
    parser.add_argument("--eval-interval", type=int, default=50)
    parser.add_argument("--checkpoint-interval", type=int, default=250)
    args = parser.parse_args()
    if min(args.steps, args.wave_batch, args.fft_batch, args.eval_batch,
           args.eval_interval, args.checkpoint_interval) < 1:
        parser.error("All update counts, batch sizes, and intervals must be positive")
    if args.device.type != "cuda" or not torch.cuda.is_available():
        parser.error("This experiment runner requires CUDA")

    import fcntl

    output = args.output / f"m{args.train_wavefronts}"
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for sampling in dict.fromkeys(args.sampling or SAMPLING_METHODS):
            train_variant(args, output, sampling)
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
