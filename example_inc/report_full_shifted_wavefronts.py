"""Summarize the completed all-tile wavefront sweep as two PDF slides."""

import csv
from math import isfinite

from utils.study_io import read, write_csv


def load_curves(root, budgets, schedules):
    curves = {}
    evaluation = None
    for waves, steps in budgets.items():
        for schedule in schedules:
            run = root / f"m{waves}_{steps}" / schedule
            condition = run / "full_mse"
            if not (condition / "result.json").is_file():
                raise ValueError(f"Incomplete training run: {condition}")
            config = read(run / "config.json")["experiment"]
            if (config["schedule"], config["train_wavefronts"], config["steps"],
                config["conditions"], config["objectives"]) != (
                    schedule, waves, steps, {"full": [16, 16]}, ["mse"]):
                raise ValueError(f"Unexpected training settings: {run}")
            settings = (config["evaluation_wavefronts"], config["seeds"]["evaluation"],
                        config["evaluation_propagation"], config["target_sha256"])
            if evaluation is not None and settings != evaluation:
                raise ValueError(f"Inconsistent evaluation settings: {run}")
            evaluation = settings
            with (condition / "evaluation.csv").open(newline="", encoding="utf-8") as stream:
                curve = {int(row["updates"]): float(row["eval_mse"]) for row in csv.DictReader(stream)}
            if (not curve or min(curve) != 0 or max(curve) != steps
                    or any(not isfinite(value) or value <= 0 for value in curve.values())):
                raise ValueError(f"Invalid evaluation history for log-scale comparison: {condition}")
            curves[waves, schedule] = curve
    return curves, evaluation[0]


def report(root, budgets, schedules):
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.lines import Line2D

    from utils.study_figures import font_family, plt

    curves, evaluation_waves = load_curves(root, budgets, schedules)
    common = max(set.intersection(*(set(curve) for curve in curves.values())))
    rows = []
    for waves, steps in budgets.items():
        row = dict(train_wavefronts=waves, final_updates=steps, common_updates=common)
        for schedule in schedules:
            curve = curves[waves, schedule]
            row[f"{schedule}_final_mse"] = curve[steps]
            row[f"{schedule}_common_mse"] = curve[common]
        rows.append(row)
    write_csv(root / "summary.csv", rows)

    japanese = font_family != "DejaVu Sans"

    def jp(ja, en):
        return ja if japanese else en

    colors = dict(zip(budgets, ("#0072B2", "#B85500", "#00805F", "#8D467C")))
    styles = {"fixed": (0, (0.6, 2.2)), "cosine": "-"}
    names = {"fixed": jp("固定", "Fixed"), "cosine": jp("cosine 減衰", "Cosine decay")}
    output = root / "full_shifted_wavefront_sweep_slides.pdf"
    temp = output.with_suffix(".tmp.pdf")
    with plt.rc_context({"text.color": "#000000", "axes.labelcolor": "#000000",
                         "xtick.color": "#000000", "ytick.color": "#000000",
                         "legend.labelcolor": "#000000", "pdf.fonttype": 42}), PdfPages(temp) as pdf:
        # Level 1 is the slide title. Level 2 labels the evaluation and comparison.
        fig = plt.figure(figsize=(13.33, 7.5), facecolor="white")
        fig.text(.055, .91, jp("全タイル Shifted ASM の学習曲線", "All-tile Shifted ASM learning curves"),
                 fontsize=28, weight="bold")
        fig.text(.055, .845, jp(f"全面通常 ASM 評価（共通 {evaluation_waves} 波面）",
                               f"Full-screen ordinary ASM evaluation ({evaluation_waves} common wavefronts)"),
                 fontsize=16)
        ax = fig.add_axes((.10, .145, .84, .64))
        for schedule in schedules:
            for waves in budgets:
                curve = curves[waves, schedule]
                updates = sorted(curve)
                ax.plot(updates, [curve[x] for x in updates], color=colors[waves], linestyle=styles[schedule],
                        dash_capstyle="round", linewidth=1.9)
        ax.set(xscale="linear", yscale="log", xlim=(0, max(budgets.values()) * 1.015),
               xlabel=jp("反復回数", "Training updates"), ylabel=jp("評価 MSE（対数軸）", "Evaluation MSE (log scale)"))
        ax.grid(axis="y", alpha=.25)
        wave_handles = [Line2D([], [], color=colors[waves], linewidth=2.4, label=f"M = {waves}") for waves in budgets]
        ax.add_artist(ax.legend(handles=wave_handles, ncols=4, loc="upper right", frameon=False, fontsize=13))
        schedule_handles = [Line2D([], [], color="black", linestyle=styles[schedule], dash_capstyle="round",
                                   linewidth=1.9, label=names[schedule]) for schedule in schedules]
        ax.legend(handles=schedule_handles, ncols=2, loc="upper right", bbox_to_anchor=(1, .91),
                  frameon=False, fontsize=13)
        pdf.savefig(fig)
        plt.close(fig)

        # The table and the training settings are parallel Level 2 sections.
        fig = plt.figure(figsize=(13.33, 7.5), facecolor="white")
        fig.text(.055, .91, jp("同じ反復回数と学習終了時の評価 MSE", "Evaluation MSE at matched and final updates"),
                 fontsize=28, weight="bold")
        fig.text(.055, .835, jp("評価結果", "Evaluation results"), fontsize=17, weight="bold")
        ax = fig.add_axes((.055, .40, .89, .39))
        ax.axis("off")
        columns = [jp("学習波面数 M", "Training waves M"), jp("最終反復", "Final update"),
                   jp(f"{common:,}回\n固定", f"Update {common:,}\nFixed"),
                   jp(f"{common:,}回\ncosine", f"Update {common:,}\nCosine"),
                   jp("最終\n固定", "Final\nFixed"), jp("最終\ncosine", "Final\nCosine")]
        cells = [(row["train_wavefronts"], f"{row['final_updates']:,}",
                  *(f"{row[f'{schedule}_{point}_mse']:.5g}" for point in ("common", "final")
                    for schedule in schedules)) for row in rows]
        table = ax.table(cellText=cells, colLabels=columns, cellLoc="center", bbox=(0, 0, 1, 1))
        table.auto_set_font_size(False)
        table.set_fontsize(15)
        for (row, _), cell in table.get_celld().items():
            cell.get_text().set_color("#000000")
            cell.set_edgecolor("#bfc6cc")
            cell.set_facecolor("#edf2f6" if row == 0 else "white")
            if row == 0:
                cell.get_text().set_weight("bold")
        fig.text(.055, .31, jp("学習条件", "Training conditions"), fontsize=17, weight="bold")
        fig.text(.055, .23, jp("振幅面・位相面とも全16タイルを使用。両区間を Shifted ASM で伝播。",
                              "All 16 tiles at each hologram plane. Shifted ASM in both intervals."), fontsize=16)
        fig.text(.055, .16, jp("平均再生強度の MSE を Adam で最適化。学習率は固定 0.05 または 0.05 から 0 まで cosine 減衰。",
                              "Adam minimizes MSE of the mean intensity. Learning rate fixed at 0.05 or cosine decay to 0."),
                 fontsize=16)
        pdf.savefig(fig)
        plt.close(fig)
    temp.replace(output)
    print(f"Slides: {output}", flush=True)
