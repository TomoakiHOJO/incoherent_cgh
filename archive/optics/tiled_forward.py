"""Out-of-core all-to-all tiled shifted-ASM propagation.

Only one input tile and one accumulated output tile are materialized at a
time.  The phase input is read through a NumPy memmap, and each completed
complex output tile is written directly to a ``.npy`` memmap.

Examples
--------
Default two-plane run::

    python archive/examples/tiled_shifted_asm_out_of_core.py

Small-scale verification against ``optics.shifted_asm.assemble_shifted_sequential``::

    python archive/examples/tiled_shifted_asm_out_of_core.py --verify-small

Custom large input::

    python archive/examples/tiled_shifted_asm_out_of_core.py \
        --phase /path/to/phase.npy --amplitude /path/to/amplitude.npy \
        --n 4096 --tile 64 --distance plane_A=0.03

Write each output tile directly to the .npy file instead of using an output
memmap::

    python archive/examples/tiled_shifted_asm_out_of_core.py --output-mode direct

This implementation prioritizes bounded working memory and numerical
agreement with ``shifted_asm_tile``.  It intentionally does not cache input
tile FFTs, omit tile pairs, or implement an adjoint operation.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import mmap
import resource
import shutil
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
EXPERIMENT_FILE = __file__

from optics.shifted_asm import assemble_shifted_sequential
from optics.experiment_utils import get_output_directory
from optics.shifted_asm import shifted_asm_tile, validate_shifted_asm_mask_options
from utils.benchmark_utils import (
    format_bytes,
    is_memory_error,
    process_peak_rss_bytes,
)
from utils.memory_monitor import RssSampler


# -----------------------------------------------------------------------------
# User-editable defaults. Command-line arguments can override these values.
# -----------------------------------------------------------------------------
VERSION = 0
N = 2048
TILE = 256
PITCH = 10e-6
WAVELENGTH = 633e-9
PAD_FACTOR = 2
BANDLIMIT = True
MASK_TYPE = "hard"
BOUNDARY_WEIGHT = 0.5
MASK_DELTA_PIXELS = 16.0
NYQUIST_AVERAGE = False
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
OUTPUT_MODE = "direct" # "memmap" or "direct"
DEVICE = "cpu"

VERSION_SETTINGS = {
    0: {
        "data_dir": PROJECT_ROOT / "data" / "random_phase",
        "amplitude_path": (
            PROJECT_ROOT
            / "data"
            / "propagation_slm"
            / "optimized_amplitude.npy"
        ),
        "distances": {"random_phase": 0.03},
    },
    1: {
        "data_dir": PROJECT_ROOT / "data" / "propagation_slm",
        "distances": {"pepper": 0.03},
    },
    2: {
        "data_dir": PROJECT_ROOT / "data" / "propagation2_slm",
        "distances": {"pepper": 0.03, "mandrill": 0.05},
    },
}


@dataclass(frozen=True)
class RunConfig:
    n: int
    tile: int
    pitch: float
    wavelength: float
    pad_factor: int
    bandlimit: bool
    distances: dict[str, float]
    phase_path: Path
    amplitude_path: Path
    output_dir: Path
    device: str
    flush_every: int
    warmup: int
    diagnose_rss: bool
    output_mode: str
    verify_small: bool
    verify_max_n: int
    mask_type: str = "hard"
    boundary_weight: float = 0.5
    mask_delta_pixels: float = 16.0
    nyquist_average: bool = False


CSV_FIELDS = (
    "n",
    "tile_size",
    "tile_count",
    "status",
    "method",
    "label",
    "pad_factor",
    "distance_metres",
    "device",
    "input_read_seconds",
    "field_tensor_creation_seconds",
    "transfer_function_generation_seconds",
    "fft_propagation_seconds",
    "propagation_total_seconds",
    "output_save_seconds",
    "end_to_end_seconds",
    "baseline_rss_bytes",
    "peak_rss_bytes",
    "peak_additional_rss_bytes",
    "process_peak_rss_bytes",
    "cuda_peak_allocated_bytes",
    "output_file_bytes",
    "estimated_peak_working_bytes",
    "available_ram_bytes_before_run",
    "rss_sample_interval_seconds",
    "rss_sample_count",
    "output_path",
    "error_type",
    "error_message",
    "tile_pair_count",
    "bandlimit",
    "mask_type",
    "boundary_weight",
    "mask_delta_pixels",
    "nyquist_average",
    "input_tile_read_seconds",
    "other_overhead_seconds",
    "elapsed_seconds",
    "tile_metrics_path",
    "diagnose_rss",
    "output_mode",
)


def parse_distance(text: str) -> tuple[str, float]:
    """Parse one command-line distance in ``LABEL=METRES`` form."""
    try:
        label, value = text.split("=", maxsplit=1)
        z = float(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "distance must have the form LABEL=METRES"
        ) from error
    if not label or z <= 0 or not math.isfinite(z):
        raise argparse.ArgumentTypeError(
            "distance label must be nonempty and METRES must be finite and > 0"
        )
    return label, z


def parse_args() -> RunConfig:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--version", type=int, choices=(0, 1, 2), default=VERSION
    )
    parser.add_argument("--n", type=int, default=N)
    parser.add_argument("--tile", type=int, default=TILE)
    parser.add_argument("--pitch", type=float, default=PITCH)
    parser.add_argument("--wavelength", type=float, default=WAVELENGTH)
    parser.add_argument("--pad-factor", type=int, default=PAD_FACTOR)
    parser.add_argument(
        "--bandlimit",
        action=argparse.BooleanOptionalAction,
        default=BANDLIMIT,
    )
    parser.add_argument(
        "--distance",
        action="append",
        type=parse_distance,
        metavar="LABEL=METRES",
        help="repeat to propagate to multiple planes",
    )
    parser.add_argument("--mask-type", choices=("hard", "soft", "inward"), default=MASK_TYPE)
    parser.add_argument("--boundary-weight", type=float, choices=(0, 0.5, 1), default=BOUNDARY_WEIGHT)
    parser.add_argument("--mask-delta-pixels", type=float, default=MASK_DELTA_PIXELS)
    parser.add_argument("--nyquist-average", action=argparse.BooleanOptionalAction, default=NYQUIST_AVERAGE)
    parser.add_argument("--phase", type=Path)
    parser.add_argument("--amplitude", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default=DEVICE)
    parser.add_argument(
        "--flush-every", type=int, default=FLUSH_EVERY_OUTPUT_TILES
    )
    parser.add_argument(
        "--warmup",
        nargs="?",
        const=1,
        default=0,
        type=int,
        metavar="COUNT",
        help="run COUNT unmeasured representative tile propagations",
    )
    parser.add_argument(
        "--diagnose-rss",
        action=argparse.BooleanOptionalAction,
        default=DIAGNOSE_RSS,
        help=(
            "measure RSS before/after output writes, flush, and madvise; "
            "this adds diagnostic overhead"
        ),
    )
    parser.add_argument(
        "--output-mode",
        choices=("memmap", "direct"),
        default=OUTPUT_MODE,
        help=(
            "write output through a NumPy memmap or direct seek/write calls "
            "to a valid .npy file"
        ),
    )
    parser.add_argument(
        "--verify-small", action="store_true", default=VERIFY_SMALL
    )
    parser.add_argument("--verify-max-n", type=int, default=VERIFY_MAX_N)
    args = parser.parse_args()

    version_settings = VERSION_SETTINGS[args.version]
    data_dir = version_settings["data_dir"]
    if args.version == 0:
        default_phase_path = data_dir / f"random_phase_{args.n}.npy"
    else:
        default_phase_path = data_dir / "phase_hologram.npy"
    default_amplitude_path = version_settings.get(
        "amplitude_path", data_dir / "optimized_amplitude.npy"
    )
    if args.distance:
        distances = dict(args.distance)
    elif args.version == VERSION:
        distances = dict(DISTANCES)
    else:
        distances = dict(version_settings["distances"])
    output_dir = args.output_dir
    if output_dir is None:
        output_dir = (
            get_output_directory(PROJECT_ROOT, EXPERIMENT_FILE)
            / f"version_{args.version}"
        )

    return RunConfig(
        n=args.n,
        tile=args.tile,
        pitch=args.pitch,
        wavelength=args.wavelength,
        pad_factor=args.pad_factor,
        bandlimit=args.bandlimit,
        distances=distances,
        phase_path=args.phase or default_phase_path,
        amplitude_path=args.amplitude or default_amplitude_path,
        output_dir=output_dir.resolve(),
        device=args.device,
        flush_every=args.flush_every,
        warmup=args.warmup,
        diagnose_rss=args.diagnose_rss,
        output_mode=args.output_mode,
        verify_small=args.verify_small,
        verify_max_n=args.verify_max_n,
        mask_type=args.mask_type,
        boundary_weight=args.boundary_weight,
        mask_delta_pixels=args.mask_delta_pixels,
        nyquist_average=args.nyquist_average,
    )


def device_peak_memory_bytes(device: str) -> int | None:
    """Return CUDA allocator peak memory when CUDA is selected."""
    if device == "cuda":
        return int(torch.cuda.max_memory_allocated())
    return None


def synchronize(device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()


def validate_static_config(config: RunConfig) -> None:
    """Validate settings without opening either input file."""
    if config.bandlimit:
        validate_shifted_asm_mask_options(
            config.mask_type, config.boundary_weight, config.mask_delta_pixels,
            nyquist_average=config.nyquist_average,
        )
    if config.n < 1 or config.tile < 1:
        raise ValueError("N and TILE must be positive")
    if config.n % config.tile != 0:
        raise ValueError("N must be divisible by TILE")
    if config.pad_factor < 1:
        raise ValueError("PAD_FACTOR must be >= 1")
    if config.pitch <= 0 or config.wavelength <= 0:
        raise ValueError("PITCH and WAVELENGTH must be positive")
    if config.flush_every < 1:
        raise ValueError("flush_every must be >= 1")
    if config.warmup < 0:
        raise ValueError("warmup count must be >= 0")
    if config.output_mode not in {"memmap", "direct"}:
        raise ValueError("OUTPUT_MODE must be 'memmap' or 'direct'")
    if not config.distances:
        raise ValueError("at least one propagation distance is required")
    if config.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")


def estimated_peak_working_bytes(config: RunConfig) -> int:
    """Estimate the bounded tile working set; FFT workspaces are excluded."""
    tile_elements = config.tile**2
    fft_elements = (config.pad_factor * config.tile) ** 2
    return int(
        tile_elements * np.dtype(np.float32).itemsize
        + 3 * tile_elements * np.dtype(np.complex64).itemsize
        + 5 * fft_elements * np.dtype(np.complex64).itemsize
    )


def run_warmup(config: RunConfig) -> float:
    """Warm one representative tile propagation outside measurement."""
    if config.warmup == 0:
        return 0.0
    started = time.perf_counter()
    print(
        f"Running {config.warmup} unmeasured representative warmup(s)...",
        flush=True,
    )
    with torch.no_grad():
        for _ in range(config.warmup):
            tile = torch.zeros(
                (config.tile, config.tile),
                dtype=torch.complex64,
                device=config.device,
            )
            synchronize(config.device)
            propagated = shifted_asm_tile(
                tile,
                wavelength=config.wavelength,
                z=next(iter(config.distances.values())),
                pitch=config.pitch,
                shift_x=0.0,
                shift_y=0.0,
                pad_factor=config.pad_factor,
                bandlimit=config.bandlimit,
                mask_type=config.mask_type,
                boundary_weight=config.boundary_weight,
                mask_delta_pixels=config.mask_delta_pixels,
                nyquist_average=config.nyquist_average,
            )
            synchronize(config.device)
            del propagated, tile
    gc.collect()
    if config.device == "cuda":
        torch.cuda.empty_cache()
    return time.perf_counter() - started


def drop_file_backed_pages(array: np.memmap) -> bool:
    """Best-effort eviction of flushed mmap pages from the process RSS.

    ``flush`` guarantees persistence but does not request eviction.  Where
    Python and the OS expose ``madvise``, MADV_DONTNEED keeps already-written
    file-backed pages from making process RSS scale with output size.  The
    kernel may retain separate filesystem cache; that cache is deliberately
    not reported as process RSS.
    """
    mapping = getattr(array, "_mmap", None)
    advice = getattr(mmap, "MADV_DONTNEED", None)
    if mapping is None or advice is None or not hasattr(mapping, "madvise"):
        return False
    try:
        mapping.madvise(advice)
    except (BufferError, OSError, ValueError):
        return False
    return True


def output_path_for(config: RunConfig, label: str) -> Path:
    return config.output_dir / f"shifted_field_{label}.npy"


def create_output_storage(
    config: RunConfig, output_path: Path
) -> tuple[np.memmap | Any, int | None]:
    """Create a valid .npy output using the selected storage mode."""
    if config.output_mode == "memmap":
        output = np.lib.format.open_memmap(
            output_path,
            mode="w+",
            dtype=np.complex64,
            shape=(config.n, config.n),
        )
        if output.shape != (config.n, config.n):
            raise RuntimeError("created output memmap has an unexpected shape")
        if output.dtype != np.complex64:
            raise RuntimeError("created output memmap has an unexpected dtype")
        return output, None

    output = output_path.open("w+b", buffering=0)
    header = {
        "descr": np.lib.format.dtype_to_descr(np.dtype(np.complex64)),
        "fortran_order": False,
        "shape": (config.n, config.n),
    }
    np.lib.format.write_array_header_2_0(output, header)
    data_offset = output.tell()
    output.truncate(
        data_offset + config.n * config.n * np.dtype(np.complex64).itemsize
    )
    return output, data_offset


def write_output_tile(
    output: np.memmap | Any,
    output_mode: str,
    tile: np.ndarray,
    *,
    output_row_start: int,
    output_column_start: int,
    full_width: int,
    data_offset: int | None,
) -> None:
    """Write one complex64 tile without materializing the full output."""
    tile = np.ascontiguousarray(tile, dtype=np.complex64)
    tile_height, tile_width = tile.shape
    if output_mode == "memmap":
        output[
            output_row_start : output_row_start + tile_height,
            output_column_start : output_column_start + tile_width,
        ] = tile
        return

    if data_offset is None:
        raise RuntimeError("direct output is missing its .npy data offset")
    itemsize = np.dtype(np.complex64).itemsize
    for local_row in range(tile_height):
        element_offset = (
            (output_row_start + local_row) * full_width
            + output_column_start
        )
        output.seek(data_offset + element_offset * itemsize)
        row_bytes = tile[local_row].tobytes(order="C")
        written = output.write(row_bytes)
        if written != len(row_bytes):
            raise OSError(
                f"short direct output write: {written}/{len(row_bytes)} bytes"
            )


def validate_config_and_inputs(
    config: RunConfig,
) -> tuple[np.memmap, float, dict[str, int | str | list[int]]]:
    """Validate configuration, mmap inputs, and available output disk space."""
    validate_static_config(config)

    for path in (config.phase_path, config.amplitude_path):
        if not path.is_file():
            raise FileNotFoundError(f"Missing: {path}")

    phase = np.load(config.phase_path, mmap_mode="r", allow_pickle=False)
    if not isinstance(phase, np.memmap):
        raise TypeError("phase input could not be opened as a NumPy memmap")
    if phase.shape != (config.n, config.n):
        raise ValueError(
            f"phase shape must be {(config.n, config.n)}, got {phase.shape}"
        )
    if phase.dtype.kind != "f":
        raise TypeError(
            f"phase dtype must be floating point, got {phase.dtype}"
        )

    amplitude_array = np.load(
        config.amplitude_path, mmap_mode="r", allow_pickle=False
    )
    if amplitude_array.size != 1 or amplitude_array.dtype.kind not in "fiu":
        raise ValueError(
            "amplitude input must contain exactly one real numeric value; "
            f"got shape={amplitude_array.shape}, dtype={amplitude_array.dtype}"
        )
    amplitude = float(amplitude_array.reshape(-1)[0])
    if not math.isfinite(amplitude) or amplitude <= 0:
        raise ValueError("amplitude must be finite and positive")

    config.output_dir.mkdir(parents=True, exist_ok=True)
    bytes_per_output = config.n * config.n * np.dtype(np.complex64).itemsize
    # A .npy header is small; reserve 4 KiB per file conservatively.
    required_bytes = len(config.distances) * (bytes_per_output + 4096)
    replaceable_bytes = sum(
        path.stat().st_size
        for label in config.distances
        if (path := output_path_for(config, label)).is_file()
    )
    free_bytes = shutil.disk_usage(config.output_dir).free
    if required_bytes > free_bytes + replaceable_bytes:
        raise OSError(
            "insufficient disk space: "
            f"required={format_bytes(required_bytes)}, "
            f"free={format_bytes(free_bytes)}, "
            f"replaceable={format_bytes(replaceable_bytes)}"
        )

    disk_info: dict[str, int | str | list[int]] = {
        "phase_shape": list(phase.shape),
        "phase_dtype": str(phase.dtype),
        "output_shape": [config.n, config.n],
        "output_dtype": str(np.dtype(np.complex64)),
        "bytes_per_output": bytes_per_output,
        "required_output_bytes_with_header_reserve": required_bytes,
        "free_disk_bytes_before_run": free_bytes,
        "replaceable_existing_output_bytes": replaceable_bytes,
        "available_ram_bytes_before_run": int(
            psutil.virtual_memory().available
        ),
    }
    return phase, amplitude, disk_info


def read_phase_tile(
    phase: np.memmap,
    row_slice: slice,
    column_slice: slice,
) -> np.ndarray:
    """Read exactly one phase tile from the input memmap."""
    return np.array(
        phase[row_slice, column_slice], dtype=np.float32, copy=True
    )


def phase_tile_to_field(
    phase_tile: np.ndarray,
    amplitude: float,
    device: str,
) -> torch.Tensor:
    """Construct one complex field tensor from an in-memory phase tile."""
    phase_tensor = torch.from_numpy(phase_tile).to(device=device)
    return (amplitude * torch.exp(1j * phase_tensor)).to(torch.complex64)


def propagate_out_of_core(
    config: RunConfig,
    phase: np.memmap,
    amplitude: float,
    sampler: RssSampler,
    *,
    label: str,
    z: float,
) -> dict[str, Any]:
    """Propagate all tile pairs while materializing one output tile at a time."""
    output_path = output_path_for(config, label)
    output_save_seconds = 0.0
    save_started = time.perf_counter()
    output, output_data_offset = create_output_storage(config, output_path)
    output_save_seconds += time.perf_counter() - save_started

    tiles_per_axis = config.n // config.tile
    tile_count = tiles_per_axis**2
    metrics_path = config.output_dir / f"tile_metrics_{label}.csv"
    propagation_started = time.perf_counter()
    output_pages_dropped = False
    input_pages_dropped = False
    input_tile_read_seconds = 0.0
    field_tensor_creation_seconds = 0.0
    fft_propagation_seconds = 0.0

    if config.device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    try:
        with metrics_path.open("w", newline="", encoding="utf-8") as metrics_file:
            writer = csv.DictWriter(
                metrics_file,
                fieldnames=(
                    "n",
                    "tile_size",
                    "output_tile_index",
                    "output_row",
                    "output_column",
                    "output_mode",
                    "is_first_tile_in_row",
                    "is_last_tile_in_row",
                    "tile_elapsed_seconds",
                    "total_elapsed_seconds",
                    "baseline_rss_bytes",
                    "current_rss_bytes",
                    "current_additional_rss_bytes",
                    "peak_rss_bytes",
                    "peak_additional_rss_bytes",
                    "rss_before_output_write_bytes",
                    "rss_after_output_write_bytes",
                    "rss_after_flush_bytes",
                    "rss_after_output_madvise_bytes",
                    "rss_after_input_madvise_bytes",
                    "output_madvise_succeeded",
                    "input_madvise_succeeded",
                    "process_peak_rss_bytes",
                    "rss_sample_count",
                    "rss_sample_interval_seconds",
                    "device_peak_memory_bytes",
                ),
            )
            writer.writeheader()

            with torch.no_grad():
                output_index = 0
                for output_row in range(tiles_per_axis):
                    for output_column in range(tiles_per_axis):
                        tile_started = time.perf_counter()
                        target = torch.zeros(
                            (config.tile, config.tile),
                            dtype=torch.complex64,
                            device=config.device,
                        )

                        for input_row in range(tiles_per_axis):
                            input_rows = slice(
                                input_row * config.tile,
                                (input_row + 1) * config.tile,
                            )
                            for input_column in range(tiles_per_axis):
                                input_columns = slice(
                                    input_column * config.tile,
                                    (input_column + 1) * config.tile,
                                )
                                section_started = time.perf_counter()
                                phase_tile = read_phase_tile(
                                    phase,
                                    input_rows,
                                    input_columns,
                                )
                                input_tile_read_seconds += (
                                    time.perf_counter() - section_started
                                )

                                section_started = time.perf_counter()
                                input_field = phase_tile_to_field(
                                    phase_tile,
                                    amplitude,
                                    config.device,
                                )
                                synchronize(config.device)
                                field_tensor_creation_seconds += (
                                    time.perf_counter() - section_started
                                )
                                shift_x = (
                                    output_row - input_row
                                ) * config.tile * config.pitch
                                shift_y = (
                                    output_column - input_column
                                ) * config.tile * config.pitch
                                synchronize(config.device)
                                section_started = time.perf_counter()
                                target.add_(
                                    shifted_asm_tile(
                                        input_field,
                                        wavelength=config.wavelength,
                                        z=z,
                                        pitch=config.pitch,
                                        shift_x=shift_x,
                                        shift_y=shift_y,
                                        pad_factor=config.pad_factor,
                                        bandlimit=config.bandlimit,
                                        mask_type=config.mask_type,
                                        boundary_weight=config.boundary_weight,
                                        mask_delta_pixels=config.mask_delta_pixels,
                                        nyquist_average=config.nyquist_average,
                                    )
                                )
                                synchronize(config.device)
                                fft_propagation_seconds += (
                                    time.perf_counter() - section_started
                                )

                        output_row_start = output_row * config.tile
                        output_column_start = output_column * config.tile
                        rss_before_output_write = (
                            sampler.current_rss_bytes()
                            if config.diagnose_rss
                            else None
                        )
                        section_started = time.perf_counter()
                        output_tile = target.detach().cpu().numpy()
                        write_output_tile(
                            output,
                            config.output_mode,
                            output_tile,
                            output_row_start=output_row_start,
                            output_column_start=output_column_start,
                            full_width=config.n,
                            data_offset=output_data_offset,
                        )
                        rss_after_output_write = (
                            sampler.current_rss_bytes()
                            if config.diagnose_rss
                            else None
                        )
                        output_index += 1

                        rss_after_flush = None
                        rss_after_output_madvise = None
                        rss_after_input_madvise = None
                        output_madvise_succeeded = None
                        input_madvise_succeeded = None
                        if output_index % config.flush_every == 0:
                            output.flush()
                            if config.diagnose_rss:
                                rss_after_flush = sampler.current_rss_bytes()
                            if config.output_mode == "memmap":
                                output_madvise_result = (
                                    drop_file_backed_pages(output)
                                )
                                output_pages_dropped = (
                                    output_madvise_result
                                    or output_pages_dropped
                                )
                                if config.diagnose_rss:
                                    output_madvise_succeeded = (
                                        output_madvise_result
                                    )
                                    rss_after_output_madvise = (
                                        sampler.current_rss_bytes()
                                    )
                            input_madvise_result = drop_file_backed_pages(phase)
                            input_pages_dropped = (
                                input_madvise_result or input_pages_dropped
                            )
                            if config.diagnose_rss:
                                input_madvise_succeeded = input_madvise_result
                                rss_after_input_madvise = (
                                    sampler.current_rss_bytes()
                                )
                        output_save_seconds += (
                            time.perf_counter() - section_started
                        )

                        tile_elapsed = time.perf_counter() - tile_started
                        total_elapsed = (
                            time.perf_counter() - propagation_started
                        )
                        sampled_peak_rss = sampler.peak_rss_bytes
                        current_rss = (
                            sampler.current_rss_bytes()
                            if config.diagnose_rss
                            else None
                        )
                        process_peak_rss = process_peak_rss_bytes()
                        device_peak = device_peak_memory_bytes(config.device)
                        writer.writerow(
                            {
                                "n": config.n,
                                "tile_size": config.tile,
                                "output_tile_index": output_index,
                                "output_row": output_row,
                                "output_column": output_column,
                                "output_mode": config.output_mode,
                                "is_first_tile_in_row": (
                                    output_column == 0
                                ),
                                "is_last_tile_in_row": (
                                    output_column == tiles_per_axis - 1
                                ),
                                "tile_elapsed_seconds": f"{tile_elapsed:.9f}",
                                "total_elapsed_seconds": f"{total_elapsed:.9f}",
                                "baseline_rss_bytes": (
                                    sampler.baseline_rss_bytes
                                ),
                                "current_rss_bytes": current_rss,
                                "current_additional_rss_bytes": (
                                    current_rss - sampler.baseline_rss_bytes
                                    if current_rss is not None
                                    else None
                                ),
                                "peak_rss_bytes": sampled_peak_rss,
                                "peak_additional_rss_bytes": max(
                                    sampled_peak_rss
                                    - sampler.baseline_rss_bytes,
                                    0,
                                ),
                                "rss_before_output_write_bytes": (
                                    rss_before_output_write
                                ),
                                "rss_after_output_write_bytes": (
                                    rss_after_output_write
                                ),
                                "rss_after_flush_bytes": rss_after_flush,
                                "rss_after_output_madvise_bytes": (
                                    rss_after_output_madvise
                                ),
                                "rss_after_input_madvise_bytes": (
                                    rss_after_input_madvise
                                ),
                                "output_madvise_succeeded": (
                                    output_madvise_succeeded
                                ),
                                "input_madvise_succeeded": (
                                    input_madvise_succeeded
                                ),
                                "process_peak_rss_bytes": process_peak_rss,
                                "rss_sample_count": sampler.sample_count,
                                "rss_sample_interval_seconds": (
                                    sampler.interval_seconds
                                ),
                                "device_peak_memory_bytes": device_peak,
                            }
                        )
                        metrics_file.flush()
                        print(
                            f"{label} z={z:g} m: output tile "
                            f"{output_index}/{tile_count}, "
                            f"tile={tile_elapsed:.3f} s, "
                            f"total={total_elapsed:.3f} s, "
                            "additional peak RSS="
                            f"{format_bytes(max(sampled_peak_rss - sampler.baseline_rss_bytes, 0))}",
                            flush=True,
                        )
    finally:
        save_started = time.perf_counter()
        output.flush()
        if config.output_mode == "direct":
            output.close()
        output_save_seconds += time.perf_counter() - save_started

    propagation_total_seconds = time.perf_counter() - propagation_started
    file_size = output_path.stat().st_size
    del output
    categorized_seconds = (
        input_tile_read_seconds
        + field_tensor_creation_seconds
        + fft_propagation_seconds
        + output_save_seconds
    )
    return {
        "label": label,
        "distance_metres": z,
        "z_metres": z,
        "output_path": str(output_path),
        "output_file_bytes": file_size,
        "output_mode": config.output_mode,
        "tile_count": tile_count,
        "tile_pair_count": tile_count**2,
        "elapsed_seconds": propagation_total_seconds,
        "input_tile_read_seconds": input_tile_read_seconds,
        "field_tensor_creation_seconds": field_tensor_creation_seconds,
        # shifted_asm_tile creates its frequency grid and transfer function
        # internally, so separating transfer generation would alter the
        # algorithm or duplicate its work.
        "transfer_function_generation_seconds": None,
        "fft_propagation_seconds": fft_propagation_seconds,
        "propagation_total_seconds": propagation_total_seconds,
        "output_save_seconds": output_save_seconds,
        "other_overhead_seconds": max(
            propagation_total_seconds - categorized_seconds,
            0.0,
        ),
        "device_peak_memory_bytes": device_peak_memory_bytes(config.device),
        "output_madvise_dontneed_used": output_pages_dropped,
        "input_madvise_dontneed_used": input_pages_dropped,
        "tile_metrics_path": str(metrics_path),
    }


def benchmark_plane(
    config: RunConfig,
    *,
    label: str,
    z: float,
) -> dict[str, Any]:
    """Measure one plane from input mmap opening through final output flush."""
    tiles_per_axis = config.n // config.tile
    tile_count = tiles_per_axis**2
    output_path = output_path_for(config, label)
    result: dict[str, Any] = {
        "status": "not_started",
        "method": "tiled_shifted_asm_out_of_core",
        "label": label,
        "n": config.n,
        "pad_factor": config.pad_factor,
        "distance_metres": z,
        "z_metres": z,
        "device": config.device,
        "input_read_seconds": None,
        "input_tile_read_seconds": None,
        "field_tensor_creation_seconds": None,
        "transfer_function_generation_seconds": None,
        "fft_propagation_seconds": None,
        "propagation_total_seconds": None,
        "output_save_seconds": None,
        "other_overhead_seconds": None,
        "end_to_end_seconds": None,
        "elapsed_seconds": None,
        "baseline_rss_bytes": None,
        "peak_rss_bytes": None,
        "peak_additional_rss_bytes": None,
        "process_peak_rss_bytes": None,
        "cuda_peak_allocated_bytes": None,
        "device_peak_memory_bytes": None,
        "output_file_bytes": None,
        "estimated_peak_working_bytes": estimated_peak_working_bytes(config),
        "available_ram_bytes_before_run": int(
            psutil.virtual_memory().available
        ),
        "rss_sample_interval_seconds": RSS_SAMPLE_INTERVAL_SECONDS,
        "rss_sample_count": None,
        "output_path": str(output_path),
        "error_type": None,
        "error_message": None,
        "tile_size": config.tile,
        "tile_count": tile_count,
        "tile_pair_count": tile_count**2,
        "bandlimit": config.bandlimit,
        "mask_type": config.mask_type,
        "boundary_weight": config.boundary_weight,
        "mask_delta_pixels": config.mask_delta_pixels,
        "nyquist_average": config.nyquist_average,
        "diagnose_rss": config.diagnose_rss,
        "output_mode": config.output_mode,
        "tile_metrics_path": str(
            config.output_dir / f"tile_metrics_{label}.csv"
        ),
        "input_validation": None,
    }
    phase: np.memmap | None = None
    amplitude: float | None = None
    sampler = RssSampler(RSS_SAMPLE_INTERVAL_SECONDS)
    if config.device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    sampler.start()
    end_to_end_started = time.perf_counter()
    try:
        section_started = time.perf_counter()
        phase, amplitude, disk_info = validate_config_and_inputs(config)
        result["input_read_seconds"] = time.perf_counter() - section_started
        result["input_validation"] = disk_info
        result["available_ram_bytes_before_run"] = int(
            disk_info["available_ram_bytes_before_run"]
        )

        propagation = propagate_out_of_core(
            config,
            phase,
            amplitude,
            sampler,
            label=label,
            z=z,
        )
        result.update(propagation)
        result["status"] = "success"
    except Exception as error:
        result["status"] = "out_of_memory" if is_memory_error(error) else "error"
        result["error_type"] = type(error).__name__
        result["error_message"] = str(error)
        if output_path.is_file():
            result["output_file_bytes"] = output_path.stat().st_size
    finally:
        result["end_to_end_seconds"] = (
            time.perf_counter() - end_to_end_started
        )
        try:
            sampler.stop()
        except Exception as sampler_error:
            if result["status"] == "success":
                result["status"] = "error"
                result["error_type"] = type(sampler_error).__name__
                result["error_message"] = str(sampler_error)

        result["baseline_rss_bytes"] = sampler.baseline_rss_bytes
        result["peak_rss_bytes"] = sampler.peak_rss_bytes
        result["peak_additional_rss_bytes"] = max(
            sampler.peak_rss_bytes - sampler.baseline_rss_bytes,
            0,
        )
        result["process_peak_rss_bytes"] = process_peak_rss_bytes()
        result["rss_sample_count"] = sampler.sample_count
        if config.device == "cuda":
            result["cuda_peak_allocated_bytes"] = int(
                torch.cuda.max_memory_allocated()
            )
            result["device_peak_memory_bytes"] = result[
                "cuda_peak_allocated_bytes"
            ]

        if result["status"] == "success":
            categorized = sum(
                float(result[key] or 0.0)
                for key in (
                    "input_read_seconds",
                    "input_tile_read_seconds",
                    "field_tensor_creation_seconds",
                    "fft_propagation_seconds",
                    "output_save_seconds",
                )
            )
            result["other_overhead_seconds"] = max(
                float(result["end_to_end_seconds"]) - categorized,
                0.0,
            )

        phase = None
        amplitude = None
        gc.collect()
        if config.device == "cuda":
            torch.cuda.empty_cache()

    return result


def write_benchmark_csv(
    path: Path,
    results: list[dict[str, Any]],
) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for result in results:
            writer.writerow({key: result.get(key) for key in CSV_FIELDS})


def verify_against_legacy_assemble_shifted(
    config: RunConfig,
    phase: np.memmap,
    amplitude: float,
    *,
    label: str,
    z: float,
) -> dict[str, float | str]:
    """Compare the memmap result with the existing in-memory implementation."""
    if config.n > config.verify_max_n:
        raise ValueError(
            f"verification requires N <= {config.verify_max_n}; got {config.n}"
        )

    full_phase = np.array(phase, dtype=np.float32, copy=True)
    phase_tensor = torch.from_numpy(full_phase).to(config.device)
    full_field = (
        amplitude * torch.exp(1j * phase_tensor)
    ).to(torch.complex64)
    with torch.no_grad():
        reference = assemble_shifted_sequential(
            full_field, tile_size=config.tile, wavelength=config.wavelength,
            z=z, pitch=config.pitch, pad_factor=config.pad_factor,
            bandlimit=config.bandlimit, mask_type=config.mask_type,
            boundary_weight=config.boundary_weight,
            mask_delta_pixels=config.mask_delta_pixels, nyquist_average=config.nyquist_average,
            progress=lambda index, total: print(
                f"z={z:.2f} m: output tile {index}/{total}", flush=True,
            ),
        ).cpu().numpy()

    actual = np.load(
        output_path_for(config, label), mmap_mode="r", allow_pickle=False
    )
    difference = np.asarray(actual) - reference
    reference_norm = max(float(np.linalg.norm(reference)), 1e-12)
    relative_l2 = float(np.linalg.norm(difference) / reference_norm)
    maximum_absolute = float(np.max(np.abs(difference)))
    print(
        f"Verification {label} z={z:g} m: "
        f"relative L2 error={relative_l2:.9g}, "
        f"maximum absolute error={maximum_absolute:.9g}",
        flush=True,
    )
    return {
        "label": label,
        "z_metres": z,
        "relative_l2_error": relative_l2,
        "maximum_absolute_error": maximum_absolute,
        "reference": "optics.shifted_asm.assemble_shifted_sequential",
    }


def json_config(config: RunConfig) -> dict[str, object]:
    result = asdict(config)
    for key in ("phase_path", "amplitude_path", "output_dir"):
        result[key] = str(result[key])
    return result


def write_summary(path: Path, summary: dict[str, object]) -> None:
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    with temporary_path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, ensure_ascii=False, allow_nan=False)
    temporary_path.replace(path)


def main() -> None:
    config = parse_args()
    validate_static_config(config)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    warmup_seconds = run_warmup(config)
    if config.warmup:
        print(f"Warmup completed in {warmup_seconds:.6f} s")

    summary_path = config.output_dir / "run_summary.json"
    benchmark_csv_path = config.output_dir / "benchmark_results.csv"
    results: list[dict[str, Any]] = []
    summary: dict[str, object] = {
        "config": json_config(config),
        "method": "tiled_shifted_asm_out_of_core",
        "input_and_disk_validation": None,
        "numerical_model": {
            "implementation": "optics.shifted_asm.shifted_asm_tile",
            "all_to_all": "every input tile contributes to every output tile",
            "bandlimit": config.bandlimit,
            "mask_type": config.mask_type,
            "boundary_weight": config.boundary_weight,
            "mask_delta_pixels": config.mask_delta_pixels,
            "nyquist_average": config.nyquist_average,
            "output_mode": config.output_mode,
            "output_storage": (
                "NumPy .npy memmap tile assignment"
                if config.output_mode == "memmap"
                else "direct seek/write of each tile row into a NumPy .npy file"
            ),
            "full_wavefront_materialized_in_ram": False,
            "transfer_functions_cached_for_all_pairs": False,
        },
        "memory_measurement": {
            "current_rss_source": "psutil.Process.memory_info().rss",
            "sampling_interval_seconds": RSS_SAMPLE_INTERVAL_SECONDS,
            "process_peak_source": (
                "resource.getrusage(RUSAGE_SELF).ru_maxrss"
            ),
            "sampling_limitation": (
                "RSS is sampled, so allocations shorter than the sampling "
                "interval may be missed."
            ),
            "additional_peak_definition": (
                "max(peak_rss_bytes - baseline_rss_bytes, 0)"
            ),
            "additional_peak_scope": (
                "Additional peak RSS is not pure algorithm storage. It can "
                "include PyTorch allocator state, FFT workspaces, Python "
                "objects, and resident mmap-backed pages. System-wide file "
                "cache is not added separately."
            ),
            "process_isolation_requirement": (
                "Run this script and benchmark_full_asm.py in independent "
                "Python processes when comparing RSS."
            ),
            "rss_diagnostics": {
                "enabled": config.diagnose_rss,
                "os_page_size_bytes": resource.getpagesize(),
                "current_rss_source": (
                    "direct psutil.Process.memory_info().rss reads"
                ),
                "measurement_points": [
                    "before output memmap tile write",
                    "after output memmap tile write",
                    "after output.flush",
                    "after output MADV_DONTNEED",
                    "after input MADV_DONTNEED",
                    "end of output tile processing",
                ],
                "disabled_behavior": (
                    "diagnostic tile CSV columns remain present but are "
                    "empty; no direct diagnostic RSS reads are performed"
                ),
                "interpretation": (
                    "A successful madvise call is recorded independently "
                    "from RSS. Success does not guarantee an immediate RSS "
                    "decrease. Diagnostic runs include psutil measurement "
                    "overhead and must not be treated as normal performance "
                    "benchmarks. Because peak RSS remains a 1 ms sampled "
                    "value, a direct current RSS read can briefly exceed the "
                    "most recently sampled peak. Output madvise fields are "
                    "empty in direct output mode because there is no output "
                    "memory mapping."
                ),
            },
        },
        "timing_measurement": {
            "clock": "time.perf_counter",
            "input_read_seconds": (
                "opening phase/amplitude with mmap and validating inputs and "
                "output disk capacity"
            ),
            "input_tile_read_seconds": (
                "cumulative copies of individual phase tiles from the input "
                "memmap; this is separate from initial input opening"
            ),
            "field_tensor_creation_seconds": (
                "cumulative conversion of phase tiles to device tensors and "
                "amplitude * exp(1j * phase)"
            ),
            "transfer_function_generation_seconds": (
                "null because shifted_asm_tile creates the frequency grid and "
                "transfer function inside the same call as FFT propagation; "
                "separating it would change or duplicate the algorithm"
            ),
            "fft_propagation_seconds": (
                "cumulative shifted_asm_tile calls including their frequency "
                "grid, transfer function, band-limit, FFT, inverse FFT, and "
                "coherent target accumulation"
            ),
            "propagation_total_seconds": (
                "wall time from start of output-tile processing through the "
                "final output flush"
            ),
            "output_save_seconds": (
                "cumulative output memmap creation, tile writes, periodic "
                "flushes, page-advice calls, and final flush"
            ),
            "end_to_end_seconds": (
                "input mmap opening and validation through completed final "
                "output flush"
            ),
            "instrumentation_note": (
                "End-to-end and propagation wall times include progress "
                "logging and tile-metrics CSV overhead; component timers do not."
            ),
            "cuda_synchronization": (
                "torch.cuda.synchronize is used around timed CUDA tile field "
                "creation and shifted propagation"
            ),
        },
        "warmup": {
            "count": config.warmup,
            "elapsed_seconds": warmup_seconds,
            "included_in_benchmark_timings": False,
            "representative_operation": (
                "one on-axis shifted_asm_tile call per warmup iteration using "
                "the configured TILE, PAD_FACTOR, BANDLIMIT, and DEVICE"
            ),
            "note": (
                "Warmup tensors are dereferenced before measurement. FFT "
                "plans, library caches, and allocator reservations may remain. "
                "ru_maxrss is process-lifetime and is not reset by warmup."
            ),
        },
        "comparison_guidance": {
            "independent_processes": True,
            "recommended_planes_per_process": 1,
            "primary_metrics": [
                "end_to_end_seconds",
                "peak_rss_bytes",
                "peak_additional_rss_bytes",
            ],
            "required_matching_parameters": [
                "N",
                "wavelength",
                "pitch",
                "distance",
                "PAD_FACTOR",
                "phase input",
                "amplitude input",
                "device",
                "warmup condition",
            ],
        },
        "software": {
            "python": sys.version,
            "numpy": np.__version__,
            "torch": torch.__version__,
            "psutil": psutil.__version__,
        },
        "results": results,
        # Compatibility with the previous summary key.
        "propagations": results,
        "verifications": [],
    }

    print(f"Device: {config.device}")
    print(f"Phase: {config.phase_path} (opened as mmap inside measurement)")
    print(f"Amplitude: {config.amplitude_path}")
    print(
        f"N={config.n}, TILE={config.tile}, PAD_FACTOR={config.pad_factor}, "
        f"BANDLIMIT={config.bandlimit}, OUTPUT_MODE={config.output_mode}"
    )
    if config.diagnose_rss:
        print(
            "RSS diagnostics: enabled (timings include direct RSS read "
            "overhead and are not normal benchmark results)"
        )
    print(
        "For fair comparison, run one plane per invocation and run full ASM "
        "in a separate Python process."
    )

    write_summary(summary_path, summary)
    write_benchmark_csv(benchmark_csv_path, results)
    for label, z in config.distances.items():
        print(f"\nBenchmarking {label}, z={z:g} m...", flush=True)
        result = benchmark_plane(config, label=label, z=z)
        results.append(result)
        if summary["input_and_disk_validation"] is None:
            summary["input_and_disk_validation"] = result.get(
                "input_validation"
            )
        write_benchmark_csv(benchmark_csv_path, results)
        write_summary(summary_path, summary)
        print(
            f"{label}: status={result['status']}, "
            f"end-to-end={result['end_to_end_seconds']:.6f} s, "
            f"baseline RSS={format_bytes(result['baseline_rss_bytes'])}, "
            f"peak RSS={format_bytes(result['peak_rss_bytes'])}, "
            "additional peak RSS="
            f"{format_bytes(result['peak_additional_rss_bytes'])}",
            flush=True,
        )

    # Verification intentionally runs only after every out-of-core propagation
    # so its full-field allocations cannot contaminate propagation RSS metrics.
    if config.verify_small:
        phase, amplitude, _ = validate_config_and_inputs(config)
        for label, z in config.distances.items():
            verification = verify_against_legacy_assemble_shifted(
                config,
                phase,
                amplitude,
                label=label,
                z=z,
            )
            summary["verifications"].append(verification)
        write_summary(summary_path, summary)

    print(f"Saved to: {config.output_dir}")
    print(f"Benchmark CSV: {benchmark_csv_path}")
    print(f"Run summary: {summary_path}")


if __name__ == "__main__":
    main()
