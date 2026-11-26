"""Run the out-of-core all-to-all tiled shifted-ASM benchmark."""

from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from archive.optics import tiled_forward as benchmark


# User-editable defaults. Command-line arguments override these values.
VERSION = 0
N = 2048
TILE = 256
PITCH = 10e-6
WAVELENGTH = 633e-9
PAD_FACTOR = 2
BANDLIMIT = True
MASK_TYPE = "hard"  # "hard", "soft", or "inward"
BOUNDARY_WEIGHT = 0.5  # hard only: 0, 0.5, or 1
MASK_DELTA_PIXELS = 16.0  # soft/inward half width in gradient/pitch units
NYQUIST_AVERAGE = False  # opt in to averaging +/- Nyquist endpoints
DISTANCES = {"pepper": 0.03, "mandrill": 0.05}
if VERSION == 0:
    DISTANCES = {"random_phase": 0.03}
if VERSION == 1:
    DISTANCES = {"pepper": 0.03}
if VERSION == 2:
    DISTANCES = {"pepper": 0.03, "mandrill": 0.05}
VERIFY_SMALL = False
VERIFY_MAX_N = 512
FLUSH_EVERY_OUTPUT_TILES = 1
RSS_SAMPLE_INTERVAL_SECONDS = 0.001
DIAGNOSE_RSS = False
OUTPUT_MODE = "direct"  # "memmap" or "direct"
DEVICE = "cpu"


def main() -> None:
    """Apply experiment defaults and run the unchanged benchmark workflow."""
    benchmark.EXPERIMENT_FILE = __file__
    for name in (
        "VERSION", "N", "TILE", "PITCH", "WAVELENGTH", "PAD_FACTOR",
        "BANDLIMIT", "MASK_TYPE", "BOUNDARY_WEIGHT", "MASK_DELTA_PIXELS",
        "NYQUIST_AVERAGE",
        "DISTANCES", "VERIFY_SMALL", "VERIFY_MAX_N",
        "FLUSH_EVERY_OUTPUT_TILES", "RSS_SAMPLE_INTERVAL_SECONDS",
        "DIAGNOSE_RSS", "OUTPUT_MODE", "DEVICE",
    ):
        setattr(benchmark, name, globals()[name])
    benchmark.main()


if __name__ == "__main__":
    main()
