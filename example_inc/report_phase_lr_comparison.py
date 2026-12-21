"""Compare the learning-rate schedules in the phase-only thinning study."""

import csv
from math import isfinite

from utils.study_io import read, write_csv


def report(output, runs, waves, steps):
    from utils.study_figures import font_family, plt

    japanese = font_family != "DejaVu Sans"
    labels = {
        "fixed": "固定 0.05" if japanese else "Fixed 0.05",
        "cosine": "cosine 減衰" if japanese else "Cosine decay",
        "fixed-025": "固定 0.025" if japanese else "Fixed 0.025",
        "step": "段階減衰 0.05 → 0.02 → 0.01" if japanese else "Step decay 0.05 → 0.02 → 0.01",
    }
    matched_keys = ("n", "tile", "wavelength", "pitch", "zh", "z1", "padding", "shifted_mask",
                    "seeds", "initial_amplitude", "initial_phase", "amplitude_bounds", "target_sha256",
                    "training_observation", "training_propagation", "evaluation_wavefronts",
                    "evaluation_propagation", "evaluation_masks")
    matched = None
    curves = {}
    summary = []
    for schedule, run in runs.items():
        condition = run / "phase_only_u"
        settings = read(run / "config.json")["experiment"]
        if ((settings["schedule"], settings["train_wavefronts"], settings["steps"]) != (schedule, waves, steps)
                or settings["conditions"].get("phase_only") != [16, 4] or "u" not in settings["objectives"]):
            raise ValueError(f"Unexpected training settings: {run}")
        current = {key: settings[key] for key in matched_keys}
        if matched is not None and current != matched:
            raise ValueError(f"Optics, target, or evaluation conditions differ: {run}")
        matched = current
        result = read(condition / "result.json")
        history = condition / "evaluation.csv"
        with history.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        updates = [int(row["updates"]) for row in rows]
        mse = [float(row["eval_mse"]) for row in rows]
        if (not rows or updates[0] != 0 or updates[-1] != steps or updates != sorted(set(updates))
                or result["updates"] != steps or mse[-1] != result["eval_mse"]
                or any(not isfinite(value) or value <= 0 for value in mse)):
            raise ValueError(f"Incomplete or invalid evaluation history: {history}")
        curves[schedule] = (updates, mse)
        first = next((row for row, value in zip(rows, mse) if value < 0.01), {})
        summary.append(dict(schedule=schedule, train_wavefronts=waves, updates=steps, final_eval_mse=mse[-1],
                            training_seconds=rows[-1]["training_seconds"],
                            updates_to_mse_below_0_01=first.get("updates"),
                            training_seconds_to_mse_below_0_01=first.get("training_seconds"),
                            evaluation_history=str(history.resolve())))
    write_csv(output / "summary.csv", summary)

    colors = {"fixed": "#576574", "cosine": "#0072B2", "fixed-025": "#00805F", "step": "#B85500"}
    with plt.rc_context({"text.color": "#000000", "axes.labelcolor": "#000000",
                         "axes.titlecolor": "#000000", "legend.labelcolor": "#000000",
                         "xtick.color": "#000000", "ytick.color": "#000000", "pdf.fonttype": 42}):
        fig, ax = plt.subplots(figsize=(8.4, 4.8), layout="constrained")
        for schedule, (updates, mse) in curves.items():
            ax.plot(updates, mse, linewidth=1.8, color=colors[schedule], label=labels[schedule],
                    linestyle=(0, (0.6, 2.2)) if schedule.startswith("fixed") else "-",
                    dash_capstyle="round")
        ax.set(title=f"位相面 4/16 タイル・U 統計量・M = {waves}" if japanese else
               f"Phase plane 4/16 tiles, U-statistic, M = {waves}",
               xlabel="反復回数" if japanese else "Training updates",
               ylabel="全面通常 ASM 評価 MSE" if japanese else "Full-screen ordinary ASM evaluation MSE",
               xlim=(0, steps), yscale="log")
        ax.grid(axis="y", alpha=.25)
        ax.legend(frameon=False, fontsize=10)
        for extension in ("png", "pdf"):
            fig.savefig(output / f"phase_lr_comparison.{extension}", dpi=200)
        plt.close(fig)
