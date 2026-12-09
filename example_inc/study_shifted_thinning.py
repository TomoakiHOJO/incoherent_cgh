"""Train full-screen shifted-ASM baselines and hologram thinning conditions."""
import argparse
import csv
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from optics.incoherent import projected_step, random_wavefronts_on_device
from optics.incoherent_phase_estimators import independent_residual_product, residual_u_statistic
from optics.incoherent_sampling import draw_two_plane_masks, evaluate_estimator, two_plane_estimates
from optics.incoherent_shifted_estimators import ShiftedTwoPlaneTileIntensityEstimator
from optics.phase_utils import make_initial_phase
from utils.study_io import digest, metadata, read, save, sync, write_csv

CASES = {"phase_only": (16, 4), "amplitude_only": (4, 16), "both_planes": (8, 8)}
LOSSES = ("product", "u")
DEFAULT_TRAIN_WAVEFRONTS = 100
DEFAULT_TRAIN_UPDATES = 8000
FULL_UPDATES, FULL_WAVEFRONTS = 4000, 30
LEARNING_RATE = 0.05
SEEDS = dict(initial=42, waves=43, evaluation=44, masks_primary=46, masks_phase_for_both=47)
REFERENCE = ROOT / "outputs_inc/2026-11-24_u50_shifted_phase_k4"
TARGET_HASH = "df8a773904cac60d107d5c4dc7404fb16f335393534fe3c0a285a8693b13a2ca"
SOURCES = (Path(__file__), ROOT / "example_inc/study_two_plane_u50.py", ROOT / "utils/study_io.py", ROOT / "utils/study_figures.py",
           *(ROOT / "optics" / (name + ".py") for name in (
               "incoherent_shifted_estimators", "incoherent_two_plane_estimators",
               "incoherent_phase_estimators", "incoherent_sampling", "incoherent_sampling_moments",
               "incoherent_subsampled", "tile_grid_propagation", "propagation", "shifted_asm",
               "incoherent", "phase_utils")))


def model_for(device, fft_batch, n=256, tile=64):
    return ShiftedTwoPlaneTileIntensityEstimator(
        n, tile, 633e-9, 1e-5, .03, .05, device=device, pad_factor=2,
        mask_delta_pixels=tile / 4, fft_batch=fft_batch, amplitude_incoherent=True,
    )


def draw_ids(case, loss_name, m, rng_a, rng_p):
    if case == "full":
        return None, None
    k = min(CASES[case])
    if loss_name == "u":
        return draw_two_plane_masks(case, rng_a, rng_p, m, k)
    ids = draw_two_plane_masks(case, rng_a, rng_p, 2, k)
    return tuple(None if plane is None else [plane[0]] * (m // 2) + [plane[1]] * (m // 2)
                 for plane in ids)


def objective(model, amplitude, phase, waves, target, ids, name, amplitude_batch, wave_batch):
    estimates = two_plane_estimates(model, amplitude, phase, waves, ids, amplitude_batch, wave_batch)
    if name == "mse":
        return (estimates.mean(0) - target).square().mean()
    if name == "u":
        return residual_u_statistic(estimates, target)
    first, second = estimates.double().chunk(2)
    return independent_residual_product(first.mean(0), second.mean(0), target)


def setup(args, *, full=False):
    historical = read(REFERENCE / "config.json")
    expected = dict(n=256, t=64, wavelength_nm=633, pitch_um=10, zh_mm=30, z1_mm=50,
                    mask_halfwidth=16., seeds=SEEDS, initial_amplitude=1, amplitude_bounds=[0, 4])
    if any(historical[key] != value for key, value in expected.items()) or digest(args.target) != TARGET_HASH:
        raise ValueError("Saved shifted-ASM configuration or target differs from the expected reference")
    wavefronts = args.train_wavefronts
    product_groups = [wavefronts // 2] * 2 if wavefronts % 2 == 0 else None
    config = dict(
        n=256, tile=64, wavelength=633e-9, pitch=1e-5, zh=.03, z1=.05, padding=2,
        conditions={key: list(value) for key, value in CASES.items()}, objectives=list(LOSSES),
        amplitude_correction="inverse retention; cross-amplitude terms cancel in the illumination mean",
        phase_correction="termwise inverse inclusion probabilities",
        training_propagation=["shifted", "shifted"], training_observation="full screen",
        shifted_mask=dict(type="soft", halfwidth_pixels=16., boundary_weight=.5, nyquist_average=True),
        initial_amplitude=1, initial_phase="random", amplitude_bounds=[0, 4], seeds=SEEDS,
        steps=args.steps, learning_rate=LEARNING_RATE, schedule="fixed",
        train_wavefronts=wavefronts, product_groups=product_groups, evaluation_wavefronts=300,
        evaluation_propagation=["asm", "asm"], evaluation_masks="all tiles on both planes",
        target_sha256=TARGET_HASH, reference_commit=historical["commit"],
        reference_config_sha256=digest(REFERENCE / "config.json"),
        source_hashes={str(path.relative_to(ROOT)): digest(path) for path in SOURCES},
        training_time="sampling through Adam; excludes held-out evaluation and output",
        device=str(args.device),
        **{key: getattr(args, key) for key in ("fft_batch", "wave_batch", "amplitude_batch",
                                               "eval_batch", "eval_interval", "checkpoint_interval")},
    )
    if full:
        config.update(conditions={"full": [16, 16]}, objectives=["mse"],
                      steps=FULL_UPDATES, train_wavefronts=FULL_WAVEFRONTS)
        del config["product_groups"]
        del config["amplitude_correction"], config["phase_correction"]
    settings = args.output / "config.json"
    if settings.exists():
        if read(settings)["experiment"] != config:
            raise ValueError("Experiment settings or source changed. Use a new output directory.")
    else:
        save(settings, dict(experiment=config, **metadata()))
    target = np.load(args.target, allow_pickle=False)
    np.save(args.output / "target.npy", target)
    return torch.from_numpy(target).to(args.device)


def train_case(args, case, name, target, evaluation, *, budget=DEFAULT_TRAIN_UPDATES,
               wavefronts=DEFAULT_TRAIN_WAVEFRONTS):
    dest = args.output / f"{case}_{name}"
    if (dest / "result.json").is_file():
        return
    dest.mkdir(parents=True, exist_ok=True)
    cp = dest / "checkpoint.pt"
    device, n = target.device, target.shape[0]
    model = model_for(device, args.fft_batch, n, n // 4)
    amplitude = torch.ones_like(target).requires_grad_()
    phase = make_initial_phase(n, device, "random", seed=SEEDS["initial"]).requires_grad_()
    optimizer = torch.optim.Adam([amplitude, phase], lr=LEARNING_RATE, fused=device.type == "cuda")
    wave_rng = torch.Generator(device=device).manual_seed(SEEDS["waves"])
    rng_a = random.Random(SEEDS["masks_primary"])
    rng_p = random.Random(SEEDS["masks_phase_for_both"])
    eval_rows, train_rows = [], []
    start, seconds = 0, 0.
    if cp.is_file():
        state = torch.load(cp, map_location="cpu", weights_only=False)
        start, seconds = state["step"], state["seconds"]
        eval_rows, train_rows = state["evaluation"], state["training"]
        with torch.no_grad():
            amplitude.copy_(state["amplitude"])
            phase.copy_(state["phase"])
        optimizer.load_state_dict(state["optimizer"])
        wave_rng.set_state(state["waves"])
        rng_a.setstate(state["masks_a"])
        rng_p.setstate(state["masks_p"])
        del state

    def evaluation_image():
        return evaluate_estimator(model, amplitude, phase, evaluation, target, batch_size=args.eval_batch)

    def record(step):
        image, mse = evaluation_image()
        eval_rows.append(dict(updates=step, training_seconds=seconds, eval_mse=mse,
                              mean_intensity=float(image.mean()),
                              intensity_ratio=float(image.mean()/target.mean())))
        print(dest.name, step, "/", budget, "MSE", mse, flush=True)
        return image

    def write_histories():
        write_csv(dest / "evaluation.csv", eval_rows)
        write_csv(dest / "training_loss.csv", train_rows)

    if not eval_rows:
        record(0)
    for step in range(start + 1, budget + 1):
        sync(device)
        began = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        ids = draw_ids(case, name, wavefronts, rng_a, rng_p)
        waves = random_wavefronts_on_device(wavefronts, n, wave_rng, device)
        loss = objective(model, amplitude, phase, waves, target, ids, name,
                         args.amplitude_batch, args.wave_batch)
        loss.backward()
        if not bool(torch.isfinite(loss) & torch.isfinite(amplitude.grad).all()
                    & torch.isfinite(phase.grad).all()):
            raise RuntimeError(f"Nonfinite loss or gradient at {dest.name} update {step}")
        projected_step(optimizer, amplitude, phase)
        sync(device)
        seconds += time.perf_counter() - began
        train_rows.append(dict(updates=step, training_seconds=seconds, learning_rate=optimizer.param_groups[0]["lr"],
                               training_loss=loss.item()))
        del waves, loss
        if step % args.eval_interval == 0 or step == budget:
            image = record(step)
        if step % args.checkpoint_interval == 0 or step == budget:
            temp = cp.with_suffix(".tmp")
            torch.save(dict(step=step, seconds=seconds, amplitude=amplitude.detach(), phase=phase.detach(),
                            optimizer=optimizer.state_dict(), waves=wave_rng.get_state(),
                            masks_a=rng_a.getstate(), masks_p=rng_p.getstate(),
                            evaluation=eval_rows, training=train_rows), temp)
            temp.replace(cp)
            write_histories()
    if start == budget:
        image, _ = evaluation_image()
        write_histories()
    for label, value in dict(amplitude=amplitude, phase=phase, intensity=image,
                             difference=image-target).items():
        np.save(dest / f"{label}.npy", value.detach().cpu().numpy())
    save(dest / "result.json", dict(case=case, loss=name, train_wavefronts=wavefronts, **eval_rows[-1]))


def csv_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def plot(root):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from utils.study_figures import font_family

    japanese = font_family != "DejaVu Sans"
    plt.rcParams.update({"text.color": "#000000", "axes.labelcolor": "#000000",
                         "axes.titlecolor": "#000000", "xtick.color": "#000000",
                         "ytick.color": "#000000", "legend.labelcolor": "#000000"})

    def label(ja, en):
        return ja if japanese else en

    def condition(row):
        case_names = {"phase_only": label("位相面のみ", "Phase only"),
                      "amplitude_only": label("振幅面のみ", "Amplitude only"),
                      "both_planes": label("両面", "Both planes"),
                      "full": label("全タイル", "All tiles")}
        loss_names = {"product": label("独立残差積", "Product"), "u": "U", "mse": "MSE"}
        return case_names[row["case"]] + " / " + loss_names[row["loss"]]

    finished = [path.parent for path in sorted(root.glob("*/result.json"))]
    if not finished:
        raise ValueError("No completed training conditions")
    target = np.load(root / "target.npy")
    outputs = [(read(path / "result.json"), np.load(path / "intensity.npy"),
                np.load(path / "difference.npy")) for path in finished]
    vmax = max(float(np.abs(diff).max()) for _, _, diff in outputs) or 1.
    fig, axs = plt.subplots(len(outputs), 3, squeeze=False, figsize=(8, 2.5*len(outputs)),
                            layout="constrained")
    for (result, image, diff), (a, b, c) in zip(outputs, axs):
        a.imshow(target, cmap="gray", vmin=0, vmax=1)
        b.imshow(image, cmap="gray", vmin=0, vmax=1)
        delta = c.imshow(diff, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        a.set_ylabel(condition(result))
        for ax in (a, b, c):
            ax.set_xticks([])
            ax.set_yticks([])
    for ax, title in zip(axs[0], (label("目標像", "Target"), label("通常 ASM 再生像", "Full ASM reconstruction"),
                                  label("再生像 − 目標像", "Reconstruction − target"))):
        ax.set_title(title)
    fig.colorbar(delta, ax=axs[:, 2], shrink=.8, label=label("符号付き強度差", "Signed intensity difference"))
    fig.savefig(root / "reconstructions.png", dpi=175)
    plt.close(fig)
    series = [(condition(result), csv_rows(path / "evaluation.csv"), csv_rows(path / "training_loss.csv"))
              for path, (result, _, _) in zip(finished, outputs)]
    for filename, fields, ylabel in (
        ("evaluation_mse", ("updates", "training_seconds"), label("共通評価 MSE", "Full ASM evaluation MSE")),
        ("intensity_ratio", ("updates",), label("平均強度比（再生像 / 目標像）", "Mean intensity / target mean")),
        ("training_loss", ("updates",), label("学習損失", "Training objective")),
    ):
        fig, axs = plt.subplots(1, len(fields), squeeze=False, figsize=(5.6*len(fields), 4),
                                layout="constrained")
        for ax, field in zip(axs[0], fields):
            for name, eval_rows, train_rows in series:
                rows = train_rows if filename == "training_loss" else eval_rows
                key = "eval_mse" if filename == "evaluation_mse" else filename
                ax.plot([float(row[field]) for row in rows], [float(row[key]) for row in rows], label=name)
            ax.set(xlabel=label("更新回数", "Updates") if field == "updates"
                          else label("累積学習時間 (s)", "Cumulative training time (s)"), ylabel=ylabel)
            ax.legend(fontsize=8)
        fig.savefig(root / (filename + ".png"), dpi=175)
        plt.close(fig)
    write_csv(root / "summary.csv", [result for result, _, _ in outputs])


def validate(device):
    from tempfile import TemporaryDirectory
    from types import SimpleNamespace
    from unittest.mock import patch

    torch.set_num_threads(2)
    n, m = 16, 4
    rng = torch.Generator(device=device).manual_seed(113)
    target = torch.rand((n, n), generator=rng, device=device)
    waves = random_wavefronts_on_device(m, n, rng, device)
    estimator = model_for(device, 2, n, n // 4)
    for case, losses in {**dict.fromkeys(CASES, LOSSES), "full": ("mse",)}.items():
        for name in losses:
            ids = draw_ids(case, name, m, random.Random(46), random.Random(47))
            a = torch.ones_like(target).requires_grad_()
            p = make_initial_phase(n, device, "random", seed=42).requires_grad_()
            samples = estimator.estimates(a, p, waves, amplitude_ids=ids[0], phase_ids=ids[1],
                                          amplitude_batch=2)
            r = samples.double() - target
            if name == "mse":
                expected = r.mean(0).square().mean()
            elif name == "u":
                expected = torch.stack([(r[i] * r[j]).mean() for i in range(m)
                                        for j in range(m) if i != j]).mean()
            else:
                for plane in ids:
                    if plane is not None:
                        assert plane[0] == plane[1] and plane[2] == plane[3]
                expected = (r[:2].mean(0) * r[2:].mean(0)).mean()
            grads = torch.autograd.grad(expected, (a, p))
            actual = objective(estimator, a, p, waves, target, ids, name, 2, 1)
            ag, pg = torch.autograd.grad(actual, (a, p))
            errors = []
            for left, right in zip((actual, ag, pg), (expected, *grads)):
                torch.testing.assert_close(left, right, rtol=2e-3, atol=1e-6, check_dtype=False)
                errors.append(float((left-right).abs().max().detach()))
            print(case, name, "max |error| loss/da/dphase:", errors, flush=True)
    with TemporaryDirectory(prefix="shifted-thinning-check-") as tmp:
        args = SimpleNamespace(output=Path(tmp), fft_batch=2, amplitude_batch=2, wave_batch=1,
                               eval_interval=1, checkpoint_interval=1, eval_batch=2)
        np.save(args.output / "target.npy", target.cpu().numpy())
        train_case(args, "both_planes", "product", target, waves, budget=2, wavefronts=m)
        dest = args.output / "both_planes_product"
        expected = {name: np.load(dest / f"{name}.npy") for name in ("intensity", "amplitude", "phase")}
        interrupted = SimpleNamespace(**{**vars(args), "output": args.output / "interrupted"})
        class SimulatedInterruption(Exception):
            pass
        original_step = projected_step
        with patch.object(sys.modules[__name__], "projected_step") as update:
            def step(*values):
                if update.call_count == 2:
                    raise SimulatedInterruption
                original_step(*values)
            update.side_effect = step
            try:
                train_case(interrupted, "both_planes", "product", target, waves, budget=2, wavefronts=m)
            except SimulatedInterruption:
                pass
            else:
                raise AssertionError("Expected second-update interruption")
        train_case(interrupted, "both_planes", "product", target, waves, budget=2, wavefronts=m)
        recovered = interrupted.output / dest.name
        assert [float(row["learning_rate"]) for row in csv_rows(recovered / "training_loss.csv")] == [0.05, 0.05]
        for name, array in expected.items():
            np.testing.assert_array_equal(np.load(recovered / f"{name}.npy"), array)
        (dest / "result.json").unlink()
        train_case(args, "both_planes", "product", target, waves, budget=2, wavefronts=m)
        np.testing.assert_array_equal(np.load(dest / "intensity.npy"), expected["intensity"])
        train_case(args, "full", "mse", target, waves, budget=2, wavefronts=m)
        full_result = read(args.output / "full_mse" / "result.json")
        assert full_result["updates"] == 2 and full_result["loss"] == "mse"
        plot(args.output)
        assert (args.output / "reconstructions.png").stat().st_size > 0
        print("Two-update smoke, interrupted resume, final-checkpoint recovery and figures passed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "train-full", "plot", "validate"))
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument("--device", type=torch.device, default=torch.device("cuda"))
    parser.add_argument("--target", type=Path, default=REFERENCE / "target.npy")
    parser.add_argument("--case", choices=CASES, action="append")
    parser.add_argument("--loss", choices=LOSSES, action="append")
    parser.add_argument("--train-wavefronts", type=int,
                        help="Incident waves per update for train (default: 100)")
    parser.add_argument("--steps", type=int,
                        help=f"Adam updates for train (default: {DEFAULT_TRAIN_UPDATES})")
    parser.add_argument("--fft-batch", type=int, default=16)
    parser.add_argument("--wave-batch", type=int, default=2)
    parser.add_argument("--amplitude-batch", type=int, default=2)
    parser.add_argument("--eval-batch", type=int, default=30)
    parser.add_argument("--eval-interval", type=int, default=50)
    parser.add_argument("--checkpoint-interval", type=int, default=250)
    args = parser.parse_args()
    if args.train_wavefronts is not None and args.action != "train":
        parser.error("--train-wavefronts applies to the train action")
    if args.steps is not None and args.action != "train":
        parser.error("--steps applies to the train action")
    if args.train_wavefronts is None:
        args.train_wavefronts = DEFAULT_TRAIN_WAVEFRONTS
    if args.steps is None:
        args.steps = DEFAULT_TRAIN_UPDATES
    if args.action == "train":
        if args.steps < 1:
            parser.error("--steps must be positive")
        if args.train_wavefronts < 2:
            parser.error("--train-wavefronts must be at least 2")
        if "product" in (args.loss or LOSSES) and args.train_wavefronts % 2:
            parser.error("The product objective requires an even --train-wavefronts")
    if args.action == "validate":
        return validate(args.device)
    if args.output is None:
        parser.error("Specify the output directory")
    if args.action == "plot":
        return plot(args.output)
    full = args.action == "train-full"
    if full and (args.case or args.loss):
        parser.error("train-full selects all tiles and MSE; omit --case and --loss")
    if args.device.type != "cuda" or not torch.cuda.is_available():
        parser.error("Full training requires CUDA; use validate --device cpu for a CPU check")
    if min(args.fft_batch, args.wave_batch, args.amplitude_batch, args.eval_batch,
           args.eval_interval, args.checkpoint_interval) < 1:
        parser.error("All batch sizes and intervals must be positive")
    import fcntl
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        target = setup(args, full=full)
        evaluation = random_wavefronts_on_device(
            300, 256, torch.Generator(device=args.device).manual_seed(SEEDS["evaluation"]), args.device)
        if full:
            train_case(args, "full", "mse", target, evaluation,
                       budget=FULL_UPDATES, wavefronts=FULL_WAVEFRONTS)
        else:
            for case in dict.fromkeys(args.case or CASES):
                for name in dict.fromkeys(args.loss or LOSSES):
                    train_case(args, case, name, target, evaluation,
                               budget=args.steps, wavefronts=args.train_wavefronts)
                    torch.cuda.empty_cache()
        plot(args.output)


if __name__ == "__main__":
    main()

