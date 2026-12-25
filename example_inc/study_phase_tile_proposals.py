"""Compare balanced phase-tile sampling and a sampled phase-plane adjoint."""

import argparse
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from example_inc.study_shifted_thinning import (
    LEARNING_RATE,
    LR_SCHEDULES,
    REFERENCE,
    SEEDS,
    objective,
    setup,
    train_case,
)
from optics.incoherent import random_wavefronts_on_device, screen_mse_terms
from optics.incoherent_sampling import draw_mask
from utils.study_io import read, save, write_csv


TILES = 16
RETAINED = 4
GF4_PRODUCT = ((0, 0, 0, 0), (0, 1, 2, 3), (0, 2, 3, 1), (0, 3, 1, 2))
# Vertical lines and y = slope * x + intercept over GF(4). Addition is XOR.
AFFINE_BLOCKS = tuple(tuple(4 * y + x for y in range(4)) for x in range(4)) + tuple(
    tuple(4 * (GF4_PRODUCT[slope][x] ^ intercept) + x for x in range(4))
    for slope in range(4) for intercept in range(4)
)
GROUP_SIZE = len(AFFINE_BLOCKS)
WAVEFRONTS = 2 * GROUP_SIZE
DEFAULT_CASES = {
    "random_pairs": ("phase_only", "product"),
    "balanced_pairs": ("phase_only", "product"),
    "full_backward": ("full", "mse"),
    "sampled_backward": ("full", "mse"),
}
CASES = {
    **DEFAULT_CASES,
    "random_pairs_u": ("phase_only", "u"),
    "balanced_pairs_u": ("phase_only", "u"),
    "balanced_shared_u780": ("phase_only", "u"),
    "balanced_shared_u": ("phase_only", "shared_u"),
}


def balanced_masks(rng):
    labels = rng.sample(range(TILES), TILES)
    blocks = [tuple(labels[tile] for tile in block) for block in AFFINE_BLOCKS]
    rng.shuffle(blocks)
    return blocks


@torch.no_grad()
def full_forward_loss_gradients(model, amplitude, phase, waves, target, *, wave_batch, phase_ids=None):
    """Full forward MSE and its adjoint restricted to selected phase-plane tiles.

    A uniform k-of-16 mask is replayed for the entire batch. Its adjoint
    contributions are scaled by 16/k before they branch to both holograms.
    The two adjoint transfer grids are sliced before propagation.
    """
    core = model.shifted
    zh_transfer, screen_transfer = model._grids(waves)
    amplitude_tiles = core._as_tiles(amplitude)
    phase_factor = torch.exp(1j * core._as_tiles(phase))

    screen_adjoint = screen_transfer.transpose(0, 1).conj()
    zh_adjoint = zh_transfer.transpose(0, 1).conj()
    selected_factor = phase_factor
    scale = 1 / len(waves)
    if phase_ids is not None:
        selected_factor = phase_factor.index_select(0, phase_ids)
        screen_adjoint = screen_adjoint.index_select(1, phase_ids)
        zh_adjoint = zh_adjoint.index_select(0, phase_ids)
        scale *= model.total_tiles / len(phase_ids)

    intensity = torch.zeros_like(core._as_tiles(target))
    forward = []
    for incident in waves.split(wave_batch):
        incident_tiles = core._as_tiles(incident)
        phase_field = model._dense(incident_tiles * amplitude_tiles, zh_transfer, core.zh) * phase_factor
        screen_field = model._dense(phase_field, screen_transfer, core.screen)
        intensity.add_(screen_field.abs().square().sum(0), alpha=1 / len(waves))
        if phase_ids is not None:
            phase_field = phase_field.index_select(1, phase_ids)
        forward.append((incident_tiles, phase_field, screen_field))

    loss, residual_gradient = screen_mse_terms(intensity, core._as_tiles(target))
    grad_amplitude = torch.zeros_like(amplitude_tiles)
    grad_phase = torch.zeros_like(selected_factor.real)
    for incident, phase_field, screen_field in forward:
        grad_screen = screen_field * residual_gradient * (2 * scale)
        grad_modulated = model._dense(grad_screen, screen_adjoint, core.screen)
        grad_phase.add_((phase_field.conj() * grad_modulated).imag.sum(0))
        grad_incident = model._dense(grad_modulated * selected_factor.conj(), zh_adjoint, core.zh)
        grad_amplitude.add_((grad_incident * incident.conj()).real.sum(0))

    if phase_ids is not None:
        dense_phase = torch.zeros_like(phase_factor.real)
        dense_phase.index_copy_(0, phase_ids, grad_phase)
        grad_phase = dense_phase
    return loss, core._as_field(grad_amplitude), core._as_field(grad_phase)


def train_variant(args, method):
    run = argparse.Namespace(**vars(args))
    run.output = args.output / method
    run.train_wavefronts = WAVEFRONTS
    run.lr_schedule = getattr(args, "lr_schedule", "fixed")
    run.amplitude_batch = 1
    case, loss_name = CASES[method]
    run.case = [case]
    run.loss = [loss_name]
    phase_only = case == "phase_only"
    shared_masks = method in ("balanced_shared_u780", "balanced_shared_u")
    options = {
        "variant": method,
        "conditions": {case: [TILES, RETAINED if phase_only else TILES]},
        "objectives": [loss_name],
        "forward_phase_tiles": RETAINED if phase_only else TILES,
        "backward_phase_tiles": TILES if method == "full_backward" else RETAINED,
    }
    if phase_only:
        options["amplitude_correction"] = "none"
        if loss_name == "u":
            if method == "random_pairs_u":
                options.update(product_groups=None, phase_mask_sampling="random",
                               residual_pairs="all off-diagonal wavefront pairs")
            else:
                options.update(product_groups=None, balanced_mask_groups=[GROUP_SIZE, GROUP_SIZE],
                               residual_pairs="all off-diagonal wavefront pairs, including within each mask group")
                if shared_masks:
                    options["shared_balanced_masks"] = True
        elif loss_name == "shared_u":
            options.update(
                product_groups=None,
                balanced_mask_groups=[GROUP_SIZE, GROUP_SIZE],
                shared_balanced_masks=True,
                residual_pairs="all 780 off-diagonal wavefront pairs plus 20 same-mask pairs counted twice (800 total)",
            )
        else:
            options["product_groups"] = [GROUP_SIZE, GROUP_SIZE]
    else:
        options.update(backward_gain=TILES / RETAINED if method == "sampled_backward" else 1.)

    def backward(model, amplitude, phase, waves, target, rng, _other_rng):
        if phase_only:
            if method in ("random_pairs", "random_pairs_u"):
                masks = [draw_mask(rng, RETAINED) for _ in range(WAVEFRONTS)]
            elif shared_masks:
                shared = balanced_masks(rng)
                masks = shared + shared
            else:
                masks = balanced_masks(rng) + balanced_masks(rng)
            loss = objective(model, amplitude, phase, waves, target, (None, masks), loss_name,
                             amplitude_batch=run.amplitude_batch, wave_batch=run.wave_batch)
            loss.backward()
            return loss
        selected = None
        if method == "sampled_backward":
            selected = torch.tensor(draw_mask(rng, RETAINED), device=waves.device)
        loss, amplitude.grad, phase.grad = full_forward_loss_gradients(
            model, amplitude, phase, waves, target, wave_batch=run.wave_batch, phase_ids=selected)
        return loss

    print(f"{method}: M={WAVEFRONTS}, {run.steps} updates, LR={LEARNING_RATE} ({run.lr_schedule})", flush=True)
    run.output.mkdir(exist_ok=True)
    target = setup(run, full=not phase_only, experiment_options=options, extra_sources=(Path(__file__).resolve(),))
    rng = torch.Generator(device=run.device).manual_seed(SEEDS["evaluation"])
    evaluation = random_wavefronts_on_device(300, target.shape[0], rng, run.device)
    train_case(run, case, loss_name, target, evaluation, budget=run.steps,
               wavefronts=WAVEFRONTS, lr_schedule=run.lr_schedule, loss_backward=backward)
    return dict(variant=method, **read(run.output / f"{case}_{loss_name}" / "result.json"))


def write_summary(output):
    rows = []
    for method, (case, loss) in CASES.items():
        result = output / method / f"{case}_{loss}" / "result.json"
        if result.is_file():
            rows.append(dict(variant=method, **read(result)))
    temp = output / "summary.tmp"
    write_csv(temp, rows)
    temp.replace(output / "summary.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--case", choices=CASES, action="append",
                        help=("Repeat to select cases. For shared 20-mask sampling, balanced_shared_u780 "
                              "uses all 780 pairs once and balanced_shared_u counts 20 same-mask pairs "
                              "twice (800 terms)."))
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--lr-schedule", choices=LR_SCHEDULES, default="fixed",
                        help="Learning-rate schedule (default: fixed). Use cosine to decay 0.05 -> 0.")
    parser.add_argument("--target", type=Path, default=REFERENCE / "target.npy")
    parser.add_argument("--device", type=torch.device, default=torch.device("cuda"))
    parser.add_argument("--wave-batch", type=int, default=2)
    parser.add_argument("--fft-batch", type=int, default=16)
    parser.add_argument("--eval-batch", type=int, default=30)
    parser.add_argument("--eval-interval", type=int, default=50)
    parser.add_argument("--checkpoint-interval", type=int, default=250)
    args = parser.parse_args()
    if args.device.type != "cuda" or not torch.cuda.is_available():
        parser.error("This experiment runner requires CUDA")
    if min(args.steps, args.wave_batch, args.fft_batch, args.eval_batch,
           args.eval_interval, args.checkpoint_interval) < 1:
        parser.error("All update counts, batch sizes, and intervals must be positive")

    import fcntl

    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        excluded = {"output", "case", "target", "device"}
        if args.lr_schedule == "fixed":
            excluded.add("lr_schedule")
        settings = {key: value for key, value in vars(args).items() if key not in excluded}
        settings.update(device=str(args.device), wavefronts=WAVEFRONTS, learning_rate=LEARNING_RATE)
        manifest = args.output / "config.json"
        if manifest.is_file() and read(manifest) != settings:
            raise ValueError("Experiment settings changed. Use a new output directory.")
        if not manifest.is_file():
            save(manifest, settings)
        for method in dict.fromkeys(args.case or DEFAULT_CASES):
            train_variant(args, method)
            write_summary(args.output)
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
