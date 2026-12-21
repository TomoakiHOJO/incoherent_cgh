"""Plot matched single-patch time and peak allocated GPU memory for Experiment 3 (backward sampling).

Uses the exact visual layout, palette, typography, and annotations of
report_matched_thinning_performance.py.
"""
import argparse
import json
from pathlib import Path
import statistics
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import MaxNLocator, MultipleLocator
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from utils.study_figures import font_family

if sys.platform == "win32" and "Meiryo" in font_manager.get_font_names():
    font_family = "Meiryo"

plt.rcParams.update({
    "font.family": font_family, "font.size": 12, "text.color": "#000000",
    "axes.labelcolor": "#000000", "axes.titlecolor": "#000000",
    "xtick.color": "#000000", "ytick.color": "#000000", "legend.labelcolor": "#000000",
    "axes.edgecolor": "#000000", "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "savefig.facecolor": "#FFFFFF", "figure.facecolor": "#FFFFFF",
})

CONDITIONS = [
    ("full_backward", "全タイル逆伝播"),
    ("sampled_backward", "逆伝播のみ間引き"),
]


def load_rows(source):
    cases = {case["condition"]: case for case in json.loads(source.read_text(encoding="utf-8"))}
    if set(cases) != {condition[0] for condition in CONDITIONS}:
        raise ValueError("Expected both full_backward and sampled_backward in comparison.json")
    rows = []
    labels = []
    meta = None
    for name, label in CONDITIONS:
        case = cases[name]
        config, iterations = case["config"], case["iterations"]
        assert (config["zh"], config["z1"], config["paired"], config["skip_zero"]) == (.03, .05, False, True)
        assert case["execution_layout"]["observation"] == "grid-aligned patch"
        assert case["loss"] == "mean intensity MSE"
        cur_meta = (config["size"], config["tile"], config["wavefronts"], config["rate"],
                    case["metadata"]["warmups"], len(iterations))
        if meta is None:
            meta = cur_meta
        else:
            assert cur_meta == meta, "Condition configs differ in comparison.json"

        fwd_tiles = case["forward_phase_tiles"]
        bwd_tiles = case["backward_phase_tiles"]
        labels.append(f"{label}\n順 {fwd_tiles} / 逆 {bwd_tiles}（MSE）")
        wall = [step["wall_ms"] / 1000 for step in iterations]
        middle = sorted(iterations, key=lambda step: step["wall_ms"])[len(iterations) // 2]
        forward = middle["stages"]["forward"]["wall_ms"] / 1000
        backward = middle["stages"]["recompute_backward"]["wall_ms"] / 1000
        other_time = statistics.median(wall) - forward - backward
        assert other_time >= middle["adam_ms"] / 1000 - 1e-6
        common = case["common_gpu_logical_bytes"]
        baseline = case["baseline_allocated_bytes"]
        allocated = max(step["peak_allocated_bytes"] for step in iterations)
        reserved = max(step["peak_reserved_bytes"] for step in iterations)
        assert common == 9 * config["size"] ** 2 * 4 and common <= baseline <= allocated <= reserved
        rows.append(dict(
            label=label, forward=forward, backward=backward, other_time=other_time,
            total=statistics.median(wall), min=min(wall), max=max(wall),
            common=common / 2 ** 20, other_initial=(baseline - common) / 2 ** 20,
            increment=(allocated - baseline) / 2 ** 20, allocated=allocated / 2 ** 20,
            reserved=reserved / 2 ** 20,
        ))
    return rows, labels, meta


def plot(rows, labels, meta, dest):
    size, tile, wavefronts, rate, warmups, updates = meta
    x = np.arange(len(rows))

    def column(key):
        return np.array([row[key] for row in rows])

    def stack(ax, layers):
        bottom = np.zeros(len(rows))
        for key, title, color in layers:
            h = column(key)
            ax.bar(x, h, .52, bottom=bottom, color=color, edgecolor="#000000", linewidth=.42, label=title)
            bottom += h
        return bottom

    fig, (ax, mem) = plt.subplots(1, 2, figsize=(13.8, 6.7))
    time_y = stack(ax, [
        ("forward", "順伝播", "#286E95"),
        ("backward", "再計算・逆伝播", "#55A79A"),
        ("other_time", "Adam・その他", "#D4A15F"),
    ])
    np.testing.assert_allclose(time_y, column("total"), rtol=0., atol=1e-12)
    ax.errorbar(x, time_y, yerr=[time_y - column("min"), column("max") - time_y], fmt="none",
                ecolor="#000000", capsize=4, linewidth=1.05)
    memory_y = stack(mem, [
        ("common", "共通状態（9枚）", "#CC4C4C"),
        ("other_initial", "計測前のその他", "#4D9970"),
        ("increment", "更新中の増加分", "#A8C6D8"),
    ])
    np.testing.assert_allclose(memory_y, column("allocated"), rtol=0., atol=1e-12)
    for i, row in enumerate(rows):
        ax.annotate(f"{row['total']:.2f}", (i, row["max"]), xytext=(0, 6), textcoords="offset points",
                    ha="center", va="bottom", fontsize=13)
        mem.annotate(f"{row['allocated']:.2f}", (i, row["allocated"]), xytext=(0, 6), textcoords="offset points",
                     ha="center", va="bottom", fontsize=13)

    for axis in (ax, mem):
        axis.set_xlim(-.55, len(rows) - .45)
        axis.set_xticks(x, labels, fontsize=11.5)
        axis.tick_params(axis="x", length=0, pad=9)
        axis.grid(axis="y", color="#DDDDDD", linewidth=.7)
        axis.set_axisbelow(True)
        axis.legend(loc="lower left", bbox_to_anchor=(0, 1.02), ncol=3, frameon=False, fontsize=10.6,
                    borderaxespad=0, handlelength=1.35, columnspacing=1.15)
    ax.set(ylim=(0, max(column("max")) * 1.15), ylabel="時間（秒）")
    ax.yaxis.set_major_locator(MaxNLocator(nbins=8, steps=[1, 2, 2.5, 5, 10]))
    mem.set(ylim=(0, max(column("allocated")) * 1.16), ylabel="メモリ（MiB）")
    mem.yaxis.set_major_locator(MaxNLocator(nbins=8, steps=[1, 2, 2.5, 5, 10]))
    ax.set_title("1更新あたりの計算時間", fontsize=17, pad=34)
    mem.set_title("ピークGPUメモリ（allocated）", fontsize=17, pad=34)
    fig.suptitle("逆伝播のみの位相タイル間引きによる更新時間とGPUメモリの比較", fontsize=20, y=.982)
    fig.text(.5, .906, f"実験3　N = {size}、T = {tile}、{wavefronts}波面／更新、格子整列パッチ（A方式）",
             ha="center", fontsize=12)
    fig.text(.5, .862, f"両区間 Shifted ASM、Zh = 3 cm、Z1 = 5 cm、学習率 {rate:g} 固定",
             ha="center", fontsize=11)
    fig.text(.5, .106, f"各条件の下段は位相面の使用タイル数（順伝播 / 逆伝播）と損失。ウォームアップ{warmups}回の後に{updates}更新を計測。",
             ha="center", fontsize=10.2)
    fig.text(.5, .067, f"時間は総時間が中央値の更新の内訳。エラーバーは最小～最大。GPUメモリは{updates}更新中の最大 allocated。",
             ha="center", fontsize=10.2)
    fig.text(.5, .032, "更新中の増加分は、各条件の計測前の割り当てとピークの差。",
             ha="center", fontsize=10.2)
    fig.subplots_adjust(left=.07, right=.977, top=.725, bottom=.226, wspace=.2)

    dest.mkdir(parents=True, exist_ok=True)
    stem = dest / f"performance_backward_sampling_N{size}_T{tile}_M{wavefronts}"
    fig.savefig(stem.with_suffix(".png"), dpi=215)
    fig.savefig(stem.with_suffix(".pdf"), metadata={"Title": f"Experiment 3: backward sampling N{size} T{tile} M{wavefronts}"})
    plt.close(fig)
    print(f"Saved: {stem.with_suffix('.png')} and {stem.with_suffix('.pdf')}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Finished benchmark output containing comparison.json")
    parser.add_argument("--output", type=Path, help="Defaults to RUN/performance_figures")
    args = parser.parse_args()
    rows, labels, meta = load_rows(args.run / "comparison.json")
    plot(rows, labels, meta, args.output or args.run / "performance_figures")


if __name__ == "__main__":
    main()
