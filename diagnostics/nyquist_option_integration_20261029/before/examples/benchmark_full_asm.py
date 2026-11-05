"""Run the full-grid Angular Spectrum forward benchmark."""

from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from optics import full_asm_benchmark as benchmark


# User-editable defaults. Command-line arguments override these values.
VERSION = 0
N = 4096
PITCH = 10e-6
WAVELENGTH = 633e-9
PAD_FACTOR = 2
DISTANCES = {"pepper": 0.03, "mandrill": 0.05}
if VERSION == 0:
    DISTANCES = {"random_phase": 0.03}
if VERSION == 1:
    DISTANCES = {"pepper": 0.03}
if VERSION == 2:
    DISTANCES = {"pepper": 0.03, "mandrill": 0.05}
DEVICE = "cpu"
RSS_SAMPLE_INTERVAL_SECONDS = 0.001
COMPARE_CHUNK_ROWS = 64


def main() -> None:
    """Apply experiment defaults and run the unchanged benchmark workflow."""
    benchmark.EXPERIMENT_FILE = __file__
    benchmark.VERSION = VERSION
    benchmark.N = N
    benchmark.PITCH = PITCH
    benchmark.WAVELENGTH = WAVELENGTH
    benchmark.PAD_FACTOR = PAD_FACTOR
    benchmark.DISTANCES = DISTANCES
    benchmark.DEVICE = DEVICE
    benchmark.RSS_SAMPLE_INTERVAL_SECONDS = RSS_SAMPLE_INTERVAL_SECONDS
    benchmark.COMPARE_CHUNK_ROWS = COMPARE_CHUNK_ROWS
    benchmark.main()


if __name__ == "__main__":
    main()
