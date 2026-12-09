"""Full-screen, all-tile Shifted ASM sweep with CUDA training-memory peaks."""

import argparse
import csv
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from optics.image_utils import load_target_intensity
from optics.incoherent import projected_step, random_wavefronts_on_device
from optics.phase_utils import make_initial_phase
from optics.tile_grid_propagation import CachedFullASM, CachedLatticeShiftedASM, ManualTwoPlane
from utils.study_io import digest, read, save, sync


TILES = (128, 64, 32, 16, 8, 4, 2)
SIZE = 256
WAVELENGTH, PITCH = 633e-9, 10e-6
DISTANCES = (0.03, 0.05)
LR, AMP_MAX = 0.05, 4.0
SEEDS = dict(initial=42, training=43, evaluation=44)
TARGET = ROOT / "data" / "targets" / "pepper.tiff"
SOURCES = (
    Path(__file__).resolve(),
    *(ROOT / "optics" / (name + ".py") for name in (
        "tile_grid_propagation", "shifted_asm", "image_utils", "phase_utils", "incoherent",
    )),
    ROOT / "utils" / "study_io.py",
    ROOT / "optics" / "propagation.py",
)
MEMORY_KEYS = ("allocated_bytes", "reserved_bytes")


def git_record(*args):
    try:
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def gpu_driver_version():
    try:
        return subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True, stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def configuration(args, device):
    experiment = dict(
        size=SIZE, tiles=args.tiles, steps=args.steps, learning_rate=LR, amplitude_max=AMP_MAX,
        target=TARGET.relative_to(ROOT).as_posix(), target_sha256=digest(TARGET), channel="red",
        target_normalization="max",
        wavelength_m=WAVELENGTH, pitch_m=PITCH, distances_m=list(DISTANCES), pad_factor=2,
        mask=dict(type=args.mask_type, halfwidth_pixels="T/4" if args.mask_type == "soft" else None,
                  boundary_weight=0.5, nyquist_average=True),
        propagation="all-tile Shifted ASM / Shifted ASM, cached lattice FFT",
        evaluation_propagation="ASM / ASM, full screen, padding 2",
        training_region="full screen", evaluation_region="full screen", seeds=SEEDS,
        train_wavefronts=args.train_wavefronts, eval_wavefronts=args.eval_wavefronts,
        wave_batch=args.wave_batch, eval_interval=args.eval_interval, psnr_data_range=1.0,
        memory="CUDA allocator max over training updates from update 2; excludes initialization and evaluation",
        source_sha256={path.relative_to(ROOT).as_posix(): digest(path) for path in SOURCES},
    )
    environment = dict(
        platform=platform.platform(), python=platform.python_version(), torch=str(torch.__version__),
        cuda=torch.version.cuda, device=str(device),
        gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        allocator_backend=torch.cuda.get_allocator_backend() if device.type == "cuda" else None,
        driver=gpu_driver_version() if device.type == "cuda" else None,
        allocation_config=os.environ.get("PYTORCH_ALLOC_CONF") or os.environ.get("PYTORCH_CUDA_ALLOC_CONF"),
    )
    return dict(experiment=experiment, environment=environment, git_commit=git_record("rev-parse", "HEAD"),
                git_status=git_record("status", "--short"))


def propagator(tile, device, *, mask_type="soft"):
    stages = [
        CachedLatticeShiftedASM(SIZE, tile, WAVELENGTH, PITCH, z, device,
                                mask_type=mask_type, mask_delta_pixels=tile / 4)
        for z in DISTANCES
    ]
    return ManualTwoPlane(*stages)


@torch.no_grad()
def evaluate(amplitude, phase, target, waves, batch, step):
    # Scope the two full-screen transfers to evaluation so they are released
    # before the next training peak is measured.
    model = ManualTwoPlane(*(CachedFullASM(SIZE, WAVELENGTH, PITCH, z, target.device) for z in DISTANCES))
    prediction = torch.zeros_like(target)
    count = len(waves)
    for incident in waves.split(batch):
        prediction.add_(model.intensity(amplitude, phase, incident.to(target.device)), alpha=len(incident) / count)
    mse = (prediction.double() - target).square().mean().item()
    if not math.isfinite(mse):
        raise RuntimeError(f"Non-finite evaluation MSE at update {step}")
    return dict(update=step, mse=mse, psnr_db=-10 * math.log10(mse) if mse else math.inf,
                mean_intensity=prediction.double().mean().item(),
                target_mean_intensity=target.double().mean().item())


def train_update(model, optimizer, amplitude, phase, target, rng, args):
    optimizer.zero_grad(set_to_none=True)
    waves = random_wavefronts_on_device(args.train_wavefronts, SIZE, rng, target.device)
    loss, amplitude.grad, phase.grad = model.loss_gradients_batched(
        amplitude, phase, waves, target, batch_size=args.wave_batch,
    )
    projected_step(optimizer, amplitude, phase, amplitude_max=AMP_MAX)
    value = loss.item()
    if not math.isfinite(value):
        raise RuntimeError("Non-finite training MSE")
    return value


def write_evaluation(path, rows):
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=("update", "mse", "psnr_db", "mean_intensity",
                                                    "target_mean_intensity"))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def train_tile(args, target, eval_waves, tile):
    folder = args.output / f"t{tile}"
    completion = folder / "result.json"
    if completion.is_file():
        print(f"T={tile}: already complete", flush=True)
        return
    folder.mkdir(exist_ok=True)
    checkpoint = folder / "checkpoint.pt"
    device = target.device
    cuda = device.type == "cuda"

    model = propagator(tile, device, mask_type=args.mask_type)
    amplitude = torch.ones_like(target).requires_grad_()
    phase = make_initial_phase(SIZE, device, seed=SEEDS["initial"]).requires_grad_()
    optimizer = torch.optim.Adam([amplitude, phase], lr=LR, fused=cuda)
    rng = torch.Generator(device=device).manual_seed(SEEDS["training"])
    rows, memory, start, elapsed = [], [], 0, 0.0
    if checkpoint.is_file():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        start, elapsed = state["step"], state["training_seconds"]
        rows, memory = state["evaluation"], state["memory"]
        with torch.no_grad():
            amplitude.copy_(state["amplitude"])
            phase.copy_(state["phase"])
        optimizer.load_state_dict(state["optimizer"])
        rng.set_state(state["rng"])
        del state
    else:
        rows.append(evaluate(amplitude, phase, target, eval_waves, args.wave_batch, 0))
        if cuda:
            torch.cuda.empty_cache()

    for step in range(start + 1, args.steps + 1):
        sync(device)
        if cuda:
            torch.cuda.reset_peak_memory_stats(device)
        began = time.perf_counter()
        training_mse = train_update(model, optimizer, amplitude, phase, target, rng, args)
        sync(device)
        elapsed += time.perf_counter() - began
        if cuda and step > 1:
            memory.append(dict(
                update=step, allocated_bytes=torch.cuda.max_memory_allocated(device),
                reserved_bytes=torch.cuda.max_memory_reserved(device),
            ))

        if step % args.eval_interval == 0 or step == args.steps:
            rows.append(evaluate(amplitude, phase, target, eval_waves, args.wave_batch, step))
            if cuda:
                # Keep free evaluation allocations out of the next reserved peak.
                torch.cuda.empty_cache()
            print(f"T={tile:3d} {step:4d}/{args.steps} train_mse={training_mse:.6g} "
                  f"eval_mse={rows[-1]['mse']:.6g} psnr={rows[-1]['psnr_db']:.3f}", flush=True)

        if step % args.checkpoint_interval == 0 or step == args.steps:
            temp = checkpoint.with_suffix(".tmp")
            torch.save(dict(
                step=step, training_seconds=elapsed, evaluation=rows, memory=memory,
                amplitude=amplitude.detach(), phase=phase.detach(),
                optimizer=optimizer.state_dict(), rng=rng.get_state(),
            ), temp)
            temp.replace(checkpoint)
            write_evaluation(folder / "evaluation.csv", rows)

    write_evaluation(folder / "evaluation.csv", rows)
    peak = {key: max(row[key] for row in memory) for key in MEMORY_KEYS} if memory else None
    save(completion, dict(tile=tile, updates=args.steps, training_seconds=elapsed, latest=rows[-1],
                          peak_memory=peak, memory_updates=len(memory)))


def plot(output):
    from utils.study_figures import plt

    experiment = read(output / "config.json")["experiment"]
    tiles = experiment["tiles"]
    steps = experiment["steps"]
    results = [read(output / f"t{tile}" / "result.json") for tile in tiles]
    if any(result["updates"] != steps for result in results):
        raise ValueError("All tile widths must finish the configured update count before plotting")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained", sharex=True)
    for tile in tiles:
        with (output / f"t{tile}" / "evaluation.csv").open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        updates = [int(row["update"]) for row in rows]
        axes[0].plot(updates, [float(row["mse"]) for row in rows], label=f"T = {tile}")
        axes[1].plot(updates, [float(row["psnr_db"]) for row in rows])
    axes[0].set(yscale="log", ylabel="MSE")
    axes[1].set(ylabel="PSNR (dB)")
    for ax in axes:
        ax.set(xlabel="更新回数", xlim=(0, steps))
        ax.grid(alpha=0.23)
    axes[0].legend(ncol=2, fontsize=9, labelcolor="#000000")
    full_asm = "evaluation_propagation" in experiment
    method = "通常ASM" if full_asm else "Shifted ASM"
    fig.suptitle(f"全面再生の精度  |  {method}、N = {SIZE}、評価 {experiment['eval_wavefronts']} 波面")
    name = "full_screen_asm_mse_psnr" if full_asm else "full_screen_mse_psnr"
    save_figure(plt, fig, output / name)

    if all(result["peak_memory"] is not None for result in results):
        fig, ax = plt.subplots(figsize=(8.1, 4.7), layout="constrained")
        x = range(len(tiles))
        for key, label, marker in zip(MEMORY_KEYS, ("Allocated", "Reserved"), ("o", "s")):
            mib = [result["peak_memory"][key] / 2**20 for result in results]
            ax.plot(x, mib, marker=marker, label=label)
        ax.set_xticks(list(x), [str(tile) for tile in tiles])
        ax.set(xlabel="タイル幅 T (px)", ylabel="ピークGPUメモリ (MiB)", ylim=(0, None))
        ax.grid(axis="y", alpha=0.23)
        ax.legend(labelcolor="#000000")
        fig.suptitle(f"全面学習時のGPUメモリ  |  N = {SIZE}、学習 {experiment['train_wavefronts']} 波面")
        ax.set_title("ウォームアップ1更新と評価を除く", fontsize=11)
        save_figure(plt, fig, output / "full_screen_peak_memory")


def save_figure(plt, fig, base):
    for suffix in (".png", ".pdf"):
        fig.savefig(base.with_suffix(suffix), dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tiles", nargs="+", type=int, choices=TILES, default=list(TILES))
    parser.add_argument("--mask-type", choices=("soft", "hard"), default="soft",
                        help="band-limit mask in both training propagation stages")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--train-wavefronts", type=int, default=30)
    parser.add_argument("--eval-wavefronts", type=int, default=300)
    parser.add_argument("--eval-interval", type=int, default=50)
    parser.add_argument("--checkpoint-interval", type=int, default=50)
    parser.add_argument("--wave-batch", type=int, default=2)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()
    if args.plot_only:
        plot(args.output)
        return
    if len(set(args.tiles)) != len(args.tiles):
        parser.error("Tile widths must be unique")
    if min(args.steps, args.train_wavefronts, args.eval_wavefronts, args.eval_interval,
           args.checkpoint_interval, args.wave_batch) < 1:
        parser.error("Update, wavefront, batch and interval counts must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this Python environment")
    if args.device == "cpu":
        torch.set_num_threads(2)
    device = torch.device(args.device)
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "config.json"
    config = configuration(args, device)
    if path.exists():
        previous = read(path)
        if any(previous[key] != config[key] for key in ("experiment", "environment")):
            parser.error("Run settings or source changed; choose a different output directory")
    else:
        save(path, config)

    target = load_target_intensity(TARGET, SIZE, device, normalization="max")
    # Keep the common held-out fields off the GPU during memory measurements.
    rng = torch.Generator(device="cpu").manual_seed(SEEDS["evaluation"])
    eval_waves = random_wavefronts_on_device(args.eval_wavefronts, SIZE, rng, "cpu")
    for tile in args.tiles:
        train_tile(args, target, eval_waves, tile)
        if device.type == "cuda":
            torch.backends.cuda.cufft_plan_cache.clear()
            torch.cuda.empty_cache()
    plot(args.output)


if __name__ == "__main__":
    main()
