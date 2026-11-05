"""Evaluate saved two-plane CGH reconstruction intensities.

Usage:
    python examples/evaluate_reconstruction.py
    python examples/evaluate_reconstruction.py outputs/another_experiment
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from optics.image_metrics import (
    compute_image_metrics,
    compute_intensity_statistics,
    json_safe_number,
)
from optics.image_utils import load_target_intensity


DATA_RANGE = 1.0
TARGET_PATHS = {
    "A": PROJECT_ROOT / "data" / "targets" / "simple_A.png",
    "B": PROJECT_ROOT / "data" / "targets" / "simple_B.png",
}


def format_number(value):
    return "inf" if math.isinf(value) else f"{value:.8g}"


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate saved CGH reconstruction intensities"
    )
    parser.add_argument(
        "experiment_dir",
        type=Path,
        nargs="?",
        default=PROJECT_ROOT / "outputs" / "inverseAandBsinpuku",
    )
    args = parser.parse_args()
    experiment_dir = args.experiment_dir.resolve()

    print("=== Reconstruction Quality ===")
    results = {"data_range": DATA_RANGE, "planes": {}}

    for plane in ("A", "B"):
        reconstructed_path = experiment_dir / f"reconstructed_{plane}.npy"
        reconstructed = np.load(reconstructed_path, allow_pickle=False)
        if reconstructed.ndim != 2:
            raise ValueError(
                f"{reconstructed_path} must contain a 2D intensity array"
            )

        target = load_target_intensity(
            TARGET_PATHS[plane],
            reconstructed.shape[0],
            device="cpu",
            channel="red",
            normalization=None,
        )
        target_stats = compute_intensity_statistics(target)
        reconstructed_stats = compute_intensity_statistics(reconstructed)
        metrics = compute_image_metrics(
            target, reconstructed, data_range=DATA_RANGE
        )

        print(f"\n[Plane {plane}]")
        print(
            "Target stats        : "
            f"min={target_stats['min']:.8g}, "
            f"max={target_stats['max']:.8g}, "
            f"mean={target_stats['mean']:.8g}"
        )
        print(
            "Reconstructed stats : "
            f"min={reconstructed_stats['min']:.8g}, "
            f"max={reconstructed_stats['max']:.8g}, "
            f"mean={reconstructed_stats['mean']:.8g}"
        )
        print(f"MSE  : {metrics['mse']:.8g}")
        print(f"PSNR : {format_number(metrics['psnr'])} dB")
        print(f"SSIM : {metrics['ssim']:.8g}")

        results["planes"][plane] = {
            "target_path": str(TARGET_PATHS[plane]),
            "reconstructed_path": str(reconstructed_path),
            "target_statistics": target_stats,
            "reconstructed_statistics": reconstructed_stats,
            "metrics": {
                name: json_safe_number(value)
                for name, value in metrics.items()
            },
        }

    output_path = experiment_dir / "quality_metrics.json"
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=2, ensure_ascii=False, allow_nan=False)
    print(f"\nSaved: {output_path}")


if __name__ == "__main__":
    main()
