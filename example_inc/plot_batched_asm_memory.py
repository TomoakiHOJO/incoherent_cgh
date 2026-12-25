"""Plot M-wavefront batched ASM vs shifted ASM time and peak GPU memory.

Uses the exact side-by-side figure layout, color palette, typography, and CSV
schema established in archive/mtg4/report_mtg4_figures.py
(performance_T512_time_memory), with graceful handling of CUDA OOM cases.
"""
import argparse
import csv
import json
from pathlib import Path
import re
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.study_figures import plt

TIME_COLORS = ("#286E95", "#55A79A", "#D4A15F")
COMMON_COLOR = "#CC4C4C"
OTHER_COLOR = "#4D9970"


def _save_csv(path, rows):
    if not rows:
        return
    fieldnames = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _save_figure(fig, stem):
    for text in fig.findobj(plt.matplotlib.text.Text):
        text.set_color("#000000")
    for ext in ("png", "svg", "pdf"):
        fig.savefig(stem.with_suffix("." + ext), dpi=200, facecolor="white")
    plt.close(fig)


def summarize(results, source):
    rows = []
    stages = []
    for result in results:
        method = result["method"]
        if method not in ("asm_gpu", "shifted_gpu"):
            continue
        cfg = result["config"]
        n, t = int(cfg["size"]), int(cfg["tile"])
        observation = result.get("metadata", {}).get("observation", "patch")
        presentation = (
            "通常ASM / 通常ASM"
            if method == "asm_gpu"
            else ("全面タイル / A方式" if observation == "patch" else "全面タイル / 全画面")
        )
        if result.get("status") != "completed":
            rows.append(dict(
                source=source, n=n, t=t, method=method, status=result.get("status", "failed"),
                observation=observation, presentation=presentation,
                wavefronts=cfg["wavefronts"],
                forward_s=None, backward_s=None, adam_s=None,
                total_s=None, min_s=None, max_s=None,
                representative_iteration=None, origin=None,
                common_mib=9 * n * n * 4 / 2**20, other_mib=None,
                peak_mib=None, reserved_mib=None,
                random_region=None,
                measured_updates=result.get("metadata", {}).get("updates"),
                warmup_updates=result.get("metadata", {}).get("warmups"),
            ))
            continue

        iters = result["iterations"]
        if not iters:
            raise ValueError(f"No measured iterations for N={n}, method={method}")
        chosen = sorted(iters, key=lambda r: r["total_ms"])[len(iters) // 2]
        ss = chosen["stages"]
        peak = max(it["peak_allocated_bytes"] for it in iters)
        reserved = max(it["peak_reserved_bytes"] for it in iters)
        common_bytes = result["common_gpu_logical_bytes"]
        row = dict(
            source=source, n=n, t=t, method=method, status="completed",
            observation=observation, presentation=presentation,
            wavefronts=cfg["wavefronts"],
            forward_s=ss["forward"]["wall_ms"] / 1000,
            backward_s=ss["recompute_backward"]["wall_ms"] / 1000,
            adam_s=(ss["moments"]["wall_ms"] + ss["parameters"]["wall_ms"]) / 1000,
            total_s=chosen["total_ms"] / 1000,
            min_s=min(r["total_ms"] for r in iters) / 1000,
            max_s=max(r["total_ms"] for r in iters) / 1000,
            representative_iteration=chosen["iteration"],
            origin=str(chosen["origin"]),
            common_mib=common_bytes / 2**20,
            other_mib=(peak - common_bytes) / 2**20,
            peak_mib=peak / 2**20,
            reserved_mib=reserved / 2**20,
            random_region=result.get("execution_layout", {}).get("random_generation_region", cfg.get("region")),
            measured_updates=len(iters),
            warmup_updates=result["metadata"]["warmups"],
        )
        assert abs(row["total_s"] - (row["forward_s"] + row["backward_s"] + row["adam_s"])) < 1e-8
        rows.append(row)
        for it in iters:
            for stage, values in it["stages"].items():
                stages.append(dict(
                    source=source, n=n, t=t, method=method,
                    iteration=it["iteration"], origin=str(it["origin"]), stage=stage,
                    **{k: v for k, v in values.items() if k != "cpu"},
                ))
    return sorted(rows, key=lambda r: (r["n"], r["method"])), stages


def draw_performance_figure(dest, rows, t, source_label, *, language="ja", gpu="RTX 3070 Ti"):
    english = language == "en"
    if language not in ("ja", "en"):
        raise ValueError("Use ja or en")
    ns = sorted(set(r["n"] for r in rows))
    if not ns:
        raise ValueError("No rows to plot")
    wavefronts = sorted(set(r["wavefronts"] for r in rows))
    if len(wavefronts) != 1:
        raise ValueError("All rows must share the same wavefront count")
    m = wavefronts[0]
    observations = sorted(set(r["observation"] for r in rows))
    observation = observations[0] if len(observations) == 1 else "patch"
    has_oom = any(r["status"] != "completed" for r in rows)
    completed_updates = sorted({r["measured_updates"] for r in rows if r["status"] == "completed"})
    n_updates = completed_updates[0] if len(completed_updates) == 1 else 3

    fig, (ax, mem) = plt.subplots(1, 2, figsize=(14, 6.4))
    indices = np.arange(len(ns)) * 2.4
    stage_labels = ["Forward", "Recompute / backward", "Adam"] if english else ["順伝播", "再計算・逆伝播", "Adam"]
    common_label = "Common state (9 arrays)" if english else "共通9枚"
    other_label = "Other allocations" if english else "その他"
    shifted_short = (
        ("Shifted / A" if english else "Shifted/A")
        if observation == "patch"
        else "Shifted"
    )

    by_key = {(r["n"], r["method"]): r for r in rows}
    time_legend_added = False
    mem_legend_added = False
    max_time = max((r["max_s"] for r in rows if r["status"] == "completed"), default=1.0)
    max_mem = max((r["peak_mib"] for r in rows if r["status"] == "completed"), default=1.0)

    for j, method in enumerate(("asm_gpu", "shifted_gpu")):
        xs = indices + (j - 0.5) * 0.78
        for idx, (x, n) in enumerate(zip(xs, ns)):
            r = by_key.get((n, method))
            if r is None:
                continue
            if r["status"] != "completed":
                oom_text = "OOM"
                ax.bar(x, max_time * 0.08, 0.64, color="#EFEFEF", edgecolor="#000000",
                       lw=0.6, linestyle="--", hatch="///")
                ax.annotate(oom_text, (x, max_time * 0.08), xytext=(0, 5),
                            textcoords="offset points", ha="center", fontsize=11, weight="bold")
                mem.bar(x, max_mem * 0.08, 0.64, color="#EFEFEF", edgecolor="#000000",
                        lw=0.6, linestyle="--", hatch="///")
                mem.annotate(oom_text, (x, max_mem * 0.08), xytext=(0, 5),
                             textcoords="offset points", ha="center", fontsize=11, weight="bold")
                continue

            bottom = 0.0
            for field, color, label in zip(("forward_s", "backward_s", "adam_s"), TIME_COLORS, stage_labels):
                h = r[field]
                ax.bar(
                    x, h, 0.64, bottom=bottom, color=color, edgecolor="black", lw=0.3,
                    label=label if not time_legend_added else None,
                )
                bottom += h
            time_legend_added = True
            ax.errorbar(
                x, bottom, yerr=[[r["total_s"] - r["min_s"]], [r["max_s"] - r["total_s"]]],
                fmt="none", ecolor="black", capsize=3, lw=1,
            )
            ax.annotate(
                f"{r['total_s']:#.3g}".rstrip("."), (x, r["max_s"]),
                xytext=(0, 5), textcoords="offset points", ha="center", fontsize=11,
            )

            mem.bar(
                x, r["common_mib"], 0.64, color=COMMON_COLOR, edgecolor="black", lw=0.3,
                label=common_label if not mem_legend_added else None,
            )
            mem.bar(
                x, r["other_mib"], 0.64, bottom=r["common_mib"], color=OTHER_COLOR,
                edgecolor="black", lw=0.3,
                label=other_label if not mem_legend_added else None,
            )
            mem_legend_added = True
            mem.annotate(
                f"{r['peak_mib']:,.2f}".rstrip("0").rstrip("."), (x, r["peak_mib"]),
                xytext=(0, 5), textcoords="offset points", ha="center", fontsize=11,
            )

    for axis in (ax, mem):
        axis.set_xticks(indices, [f"N={n:,}" for n in ns])
        axis.set_ylim(bottom=0)
        axis.margins(y=0.18)
        axis.yaxis.grid(color="#dddddd", lw=0.6)
        axis.set_axisbelow(True)
        axis.legend(loc="upper left", frameon=False, fontsize=11)
        for x in indices:
            axis.text(x - 0.39, -0.075, "ASM", transform=axis.get_xaxis_transform(), ha="center", fontsize=10)
            axis.text(x + 0.39, -0.075, shifted_short, transform=axis.get_xaxis_transform(), ha="center", fontsize=10)
        axis.tick_params(axis="x", pad=31)

    ax.set_title("Time per update" if english else "1更新あたりの計算時間")
    ax.set_ylabel("Time (s)" if english else "時間（秒）")
    mem.set_title("Peak GPU memory" if english else "ピークGPUメモリ")
    mem.set_ylabel("Memory (MiB)" if english else "メモリ（MiB）")

    fig.suptitle(
        f"Incoherent illumination ({m}-wavefront batched) | GPU-resident | T = {t}"
        if english
        else f"インコヒーレント光・M={m}波面一括・GPU保持：T={t}固定",
        fontsize=18, y=0.98,
    )
    obs_text = (
        ("Same aligned output patch for both methods" if observation == "patch" else "Full-screen observation")
        if english
        else ("通常ASMも同じ格子整列パッチで損失を計算。" if observation == "patch" else "両方式とも全画面で損失を計算。")
    )
    subtitle = (
        f"{m} wavefronts/update (batched) | Zh = 3 cm | Z1 = 5 cm | {gpu} | {obs_text}"
        if english
        else f"{m}波面／更新（一括処理）、Zh=3 cm、Z1=5 cm、{gpu}。{obs_text}"
    )
    fig.text(0.5, 0.91, subtitle, ha="center", fontsize=11)
    oom_note = (
        (" OOM = CUDA out of memory." if has_oom else "")
        if english
        else (" OOMはCUDAメモリ不足。" if has_oom else "")
    )
    fig.text(
        0.5, 0.055,
        (
            f"Time: median-total update; error bars: min-max of {n_updates} updates. "
            f"Memory: maximum allocated over {n_updates} updates.{oom_note}"
        )
        if english
        else (
            f"時間：総時間が中央値の実更新を積み上げ、誤差線は{n_updates}更新の最小〜最大。"
            f"メモリ：{n_updates}更新中の最大allocated。{oom_note}"
        ),
        ha="center", fontsize=10,
    )
    fig.text(
        0.5, 0.02,
        source_label + (
            "  Common state: 9 N² float32 arrays; 1 MiB = 2^20 bytes."
            if english
            else "　共通状態=N² float32×9、1 MiB=2^20 bytes。"
        ),
        ha="center", fontsize=10,
    )
    fig.subplots_adjust(left=0.075, right=0.98, top=0.82, bottom=0.23, wspace=0.23)
    if english:
        assert not any(
            re.search(r"[\u3040-\u30ff\u3400-\u9fff]", x.get_text())
            for x in fig.findobj(plt.matplotlib.text.Text)
        )
    stem = dest / f"performance_T{t}_batched_M{m}_time_memory{'_en' if english else ''}"
    _save_figure(fig, stem)
    return stem


def plot_run(run_dir: Path, *, language="ja", output: Path | None = None):
    results = [
        case for case in json.loads((run_dir / "comparison.json").read_text(encoding="utf-8"))
        if case["method"] in ("asm_gpu", "shifted_gpu")
    ]
    tiles = {case["config"]["tile"] for case in results}
    if len(tiles) != 1:
        raise ValueError(f"Expected a single tile size T across cases, got {sorted(tiles)}")
    t = tiles.pop()
    gpus = {case["metadata"]["gpu"] for case in results if case.get("metadata", {}).get("gpu")}
    gpu = gpus.pop() if len(gpus) == 1 else "GPU"
    rows, stages = summarize(results, run_dir.name)
    completed = [r for r in rows if r["status"] == "completed"]
    if completed and all(r["random_region"] == (r["n"] if r["method"] == "asm_gpu" else t) for r in completed):
        label = (
            "Wavefront RNG unit: N×N (ASM), T×T (shifted ASM)."
            if language == "en"
            else "学習波面の生成単位：通常ASMはN×N、shifted ASMはT×T。"
        )
    else:
        label = (
            "Wavefront RNG unit recorded in summary CSV."
            if language == "en"
            else "学習波面の生成単位は集計CSVに記録。"
        )
    dest = output or (run_dir / "performance_figures")
    dest.mkdir(parents=True, exist_ok=True)
    stem = draw_performance_figure(dest, rows, t, label, language=language, gpu=gpu)
    _save_csv(dest / "performance_summary.csv", rows)
    _save_csv(dest / "performance_stages.csv", stages)
    print(f"Saved performance figures: {stem}.png/.svg/.pdf", flush=True)
    return dest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Benchmark output directory containing comparison.json")
    parser.add_argument("--language", choices=("ja", "en"), default="ja")
    parser.add_argument("--output", type=Path, help="Defaults to RUN/performance_figures")
    args = parser.parse_args()
    plot_run(args.run.resolve(), language=args.language, output=args.output)


if __name__ == "__main__":
    main()
