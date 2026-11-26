"""Plot RSS diagnostics produced by tiled_shifted_asm_out_of_core.py.

Example::

    python archive/examples/analyze_tiled_rss.py \
        outputs/tiled_shifted_asm_out_of_core/version_0/tile_metrics_random_phase.csv
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


MIB = 1024**2
REQUIRED_COLUMNS = {
    "output_tile_index",
    "output_row",
    "is_first_tile_in_row",
    "is_last_tile_in_row",
    "current_rss_bytes",
    "peak_rss_bytes",
    "rss_before_output_write_bytes",
    "rss_after_output_write_bytes",
    "rss_after_flush_bytes",
    "rss_after_output_madvise_bytes",
    "rss_after_input_madvise_bytes",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", type=Path, help="diagnostic tile CSV")
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="PNG directory (default: the CSV directory)",
    )
    parser.add_argument("--dpi", type=int, default=150)
    return parser.parse_args()


def parse_bool(text: str) -> bool:
    return text.strip().lower() in {"1", "true", "yes"}


def optional_mib(text: str) -> float:
    return float(text) / MIB if text.strip() else np.nan


def load_metrics(path: Path) -> dict[str, np.ndarray]:
    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        missing = REQUIRED_COLUMNS.difference(reader.fieldnames or ())
        if missing:
            raise ValueError(
                "CSV does not contain RSS diagnostic columns: "
                + ", ".join(sorted(missing))
            )
        rows = list(reader)
    if not rows:
        raise ValueError(f"CSV contains no tile rows: {path}")
    if not any(row["current_rss_bytes"].strip() for row in rows):
        raise ValueError(
            "current_rss_bytes is empty. Re-run propagation with "
            "--diagnose-rss."
        )

    integer_columns = ("output_tile_index", "output_row")
    rss_columns = (
        "current_rss_bytes",
        "peak_rss_bytes",
        "rss_before_output_write_bytes",
        "rss_after_output_write_bytes",
        "rss_after_flush_bytes",
        "rss_after_output_madvise_bytes",
        "rss_after_input_madvise_bytes",
    )
    result: dict[str, np.ndarray] = {
        name: np.asarray([int(row[name]) for row in rows], dtype=np.int64)
        for name in integer_columns
    }
    result.update(
        {
            name: np.asarray(
                [optional_mib(row[name]) for row in rows], dtype=np.float64
            )
            for name in rss_columns
        }
    )
    result["is_first_tile_in_row"] = np.asarray(
        [parse_bool(row["is_first_tile_in_row"]) for row in rows], dtype=bool
    )
    result["is_last_tile_in_row"] = np.asarray(
        [parse_bool(row["is_last_tile_in_row"]) for row in rows], dtype=bool
    )
    return result


def add_row_boundaries(ax: plt.Axes, metrics: dict[str, np.ndarray]) -> None:
    first_indices = metrics["output_tile_index"][
        metrics["is_first_tile_in_row"]
    ]
    for index in first_indices[1:]:
        ax.axvline(index - 0.5, color="0.75", linewidth=0.8, linestyle="--")


def finish_figure(fig: plt.Figure, path: Path, dpi: int) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


def plot_current_and_peak(
    metrics: dict[str, np.ndarray], path: Path, dpi: int
) -> None:
    x = metrics["output_tile_index"]
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(x, metrics["current_rss_bytes"], label="Current RSS", linewidth=1.5)
    ax.plot(x, metrics["peak_rss_bytes"], label="Peak RSS", linewidth=1.5)
    add_row_boundaries(ax, metrics)
    ax.set(xlabel="Output tile index", ylabel="RSS [MiB]", title="Current and peak RSS by output tile")
    ax.grid(alpha=0.25)
    ax.legend()
    finish_figure(fig, path, dpi)


def plot_write_stages(
    metrics: dict[str, np.ndarray], path: Path, dpi: int
) -> None:
    x = metrics["output_tile_index"]
    series = (
        ("rss_before_output_write_bytes", "Before output write"),
        ("rss_after_output_write_bytes", "After output write"),
        ("rss_after_flush_bytes", "After flush"),
        ("rss_after_output_madvise_bytes", "After output madvise"),
        ("rss_after_input_madvise_bytes", "After input madvise"),
    )
    fig, ax = plt.subplots(figsize=(11, 6))
    for key, label in series:
        values = metrics[key]
        if np.all(np.isnan(values)):
            continue
        ax.plot(
            x,
            values,
            label=label,
            linewidth=1.2,
            marker=".",
            markersize=3,
        )
    add_row_boundaries(ax, metrics)
    ax.set(xlabel="Output tile index", ylabel="RSS [MiB]", title="RSS around output write, flush, and madvise")
    ax.grid(alpha=0.25)
    ax.legend(ncol=2)
    finish_figure(fig, path, dpi)


def plot_by_output_row(
    metrics: dict[str, np.ndarray], path: Path, dpi: int
) -> None:
    last = metrics["is_last_tile_in_row"]
    rows = metrics["output_row"][last]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(rows, metrics["current_rss_bytes"][last], marker="o", label="Current RSS at row end")
    ax.plot(rows, metrics["peak_rss_bytes"][last], marker="o", label="Peak RSS at row end")
    ax.set_xticks(rows)
    ax.set(xlabel="Output row index", ylabel="RSS [MiB]", title="RSS at the end of each output row")
    ax.grid(alpha=0.25)
    ax.legend()
    finish_figure(fig, path, dpi)


def main() -> None:
    args = parse_args()
    csv_path = args.csv_path.resolve()
    output_dir = (args.output_dir or csv_path.parent).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics = load_metrics(csv_path)
    stem = csv_path.stem
    plot_current_and_peak(
        metrics, output_dir / f"{stem}_current_peak.png", args.dpi
    )
    plot_write_stages(
        metrics, output_dir / f"{stem}_write_flush_madvise.png", args.dpi
    )
    plot_by_output_row(
        metrics, output_dir / f"{stem}_by_output_row.png", args.dpi
    )


if __name__ == "__main__":
    main()
