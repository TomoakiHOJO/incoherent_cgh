"""Benchmark full-grid Angular Spectrum propagation time and peak memory.

The numerical propagation model is the existing
``optics.propagation.AngularSpectrum`` implementation.  Each plane is
measured from input-file loading through ``.npy`` output persistence.  Run
this benchmark and the out-of-core benchmark in independent Python processes
when comparing RSS measurements.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import shutil
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import psutil
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
EXPERIMENT_FILE = __file__

from optics.experiment_utils import get_output_directory
from optics.propagation import AngularSpectrum
from utils.benchmark_utils import (
    format_bytes,
    is_memory_error,
    process_peak_rss_bytes,
)
from utils.memory_monitor import RssSampler


# -----------------------------------------------------------------------------
# User-editable defaults. Command-line arguments override these values.
# -----------------------------------------------------------------------------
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
)


@dataclass(frozen=True)
class RunConfig:
    version: int
    n: int
    pitch: float
    wavelength: float
    pad_factor: int
    distances: dict[str, float]
    phase_path: Path
    amplitude_path: Path
    output_dir: Path
    device: str
    warmup: int
    compare_tiled: bool
    tiled_dir: Path
    compare_chunk_rows: int


def parse_distance(text: str) -> tuple[str, float]:
    try:
        label, value = text.split("=", maxsplit=1)
        z = float(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "distance must have the form LABEL=METRES"
        ) from error
    if not label or "/" in label or "\\" in label:
        raise argparse.ArgumentTypeError(
            "distance label must be nonempty and must not contain path separators"
        )
    if not math.isfinite(z) or z <= 0:
        raise argparse.ArgumentTypeError("distance must be finite and positive")
    return label, z


def parse_args() -> RunConfig:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--version", type=int, choices=(0, 1, 2), default=VERSION
    )
    parser.add_argument("--n", type=int, default=N)
    parser.add_argument(
        "--pad-factor", type=int, choices=(1, 2, 4), default=PAD_FACTOR
    )
    parser.add_argument(
        "--distance",
        action="append",
        type=parse_distance,
        metavar="LABEL=METRES",
        help="repeat to benchmark multiple propagation planes",
    )
    parser.add_argument("--phase", type=Path)
    parser.add_argument("--amplitude", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default=DEVICE)
    parser.add_argument(
        "--warmup",
        nargs="?",
        const=1,
        default=0,
        type=int,
        metavar="COUNT",
        help="run COUNT unmeasured FFT warmups (default when present: 1)",
    )
    parser.add_argument("--compare-tiled", action="store_true")
    parser.add_argument("--tiled-dir", type=Path)
    parser.add_argument(
        "--compare-chunk-rows", type=int, default=COMPARE_CHUNK_ROWS
    )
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
    tiled_dir = args.tiled_dir
    if tiled_dir is None:
        tiled_dir = (
            PROJECT_ROOT
            / "outputs"
            / "tiled_shifted_asm_out_of_core"
            / f"version_{args.version}"
        )

    return RunConfig(
        version=args.version,
        n=args.n,
        pitch=PITCH,
        wavelength=WAVELENGTH,
        pad_factor=args.pad_factor,
        distances=distances,
        phase_path=(args.phase or default_phase_path).resolve(),
        amplitude_path=(args.amplitude or default_amplitude_path).resolve(),
        output_dir=output_dir.resolve(),
        device=args.device,
        warmup=args.warmup,
        compare_tiled=args.compare_tiled,
        tiled_dir=tiled_dir.resolve(),
        compare_chunk_rows=args.compare_chunk_rows,
    )


def synchronize(device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()


def estimated_memory(config: RunConfig) -> dict[str, int]:
    """Return explicit array capacities and a conservative peak estimate."""
    n2 = config.n**2
    padded_n = config.n * config.pad_factor
    padded_n2 = padded_n**2
    float32_bytes = np.dtype(np.float32).itemsize
    complex64_bytes = np.dtype(np.complex64).itemsize

    phase_bytes = n2 * float32_bytes
    field_bytes = n2 * complex64_bytes
    padded_real_array_bytes = padded_n2 * float32_bytes
    padded_complex_array_bytes = padded_n2 * complex64_bytes
    # Forward can simultaneously retain OTF, padded input, spectrum,
    # spectrum*OTF, and propagated grid. This is an estimate, not a guarantee;
    # FFT workspaces and allocator overhead are implementation-dependent.
    representative_forward_complex_arrays = 5
    estimated_peak = (
        phase_bytes
        + field_bytes
        + representative_forward_complex_arrays * padded_complex_array_bytes
    )
    return {
        "phase_float32_bytes": phase_bytes,
        "input_field_complex64_bytes": field_bytes,
        "one_padded_real_float32_array_bytes": padded_real_array_bytes,
        "one_padded_complex64_array_bytes": padded_complex_array_bytes,
        "representative_padded_complex_array_count": (
            representative_forward_complex_arrays
        ),
        "estimated_peak_working_bytes": estimated_peak,
        "output_complex64_bytes": field_bytes,
    }


def validate_inputs(config: RunConfig) -> dict[str, Any]:
    if config.n < 1:
        raise ValueError("N must be positive")
    if config.pad_factor not in (1, 2, 4):
        raise ValueError("PAD_FACTOR must be one of 1, 2, or 4")
    if config.pitch <= 0 or config.wavelength <= 0:
        raise ValueError("PITCH and WAVELENGTH must be positive")
    if config.warmup < 0:
        raise ValueError("warmup count must be >= 0")
    if config.compare_chunk_rows < 1:
        raise ValueError("compare chunk rows must be positive")
    if config.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    if not config.distances:
        raise ValueError("at least one propagation distance is required")

    for path in (config.phase_path, config.amplitude_path):
        if not path.is_file():
            raise FileNotFoundError(f"Missing: {path}")

    phase_header = np.load(
        config.phase_path, mmap_mode="r", allow_pickle=False
    )
    if phase_header.shape != (config.n, config.n):
        raise ValueError(
            f"phase shape must be {(config.n, config.n)}, "
            f"got {phase_header.shape}"
        )
    if phase_header.dtype.kind != "f":
        raise TypeError(
            f"phase dtype must be floating point, got {phase_header.dtype}"
        )

    amplitude_header = np.load(
        config.amplitude_path, mmap_mode="r", allow_pickle=False
    )
    if amplitude_header.size != 1 or amplitude_header.dtype.kind not in "fiu":
        raise ValueError(
            "amplitude must contain exactly one real numeric value; "
            f"got shape={amplitude_header.shape}, dtype={amplitude_header.dtype}"
        )
    amplitude = float(amplitude_header.reshape(-1)[0])
    if not math.isfinite(amplitude) or amplitude <= 0:
        raise ValueError("amplitude must be finite and positive")

    config.output_dir.mkdir(parents=True, exist_ok=True)
    required_output_bytes = len(config.distances) * (
        config.n**2 * np.dtype(np.complex64).itemsize + 4096
    )
    replaceable_bytes = sum(
        path.stat().st_size
        for label in config.distances
        if (
            path := config.output_dir / f"full_asm_field_{label}.npy"
        ).is_file()
    )
    disk_free = shutil.disk_usage(config.output_dir).free
    if required_output_bytes > disk_free + replaceable_bytes:
        raise OSError(
            "insufficient output disk space: "
            f"required={format_bytes(required_output_bytes)}, "
            f"free={format_bytes(disk_free)}, "
            f"replaceable={format_bytes(replaceable_bytes)}"
        )

    available_ram = int(psutil.virtual_memory().available)
    memory_estimate = estimated_memory(config)
    warning_threshold = int(0.75 * available_ram)
    warning = memory_estimate["estimated_peak_working_bytes"] >= warning_threshold
    return {
        "phase_shape": list(phase_header.shape),
        "phase_dtype": str(phase_header.dtype),
        "amplitude_dtype": str(amplitude_header.dtype),
        "amplitude": amplitude,
        "required_output_bytes_with_header_reserve": required_output_bytes,
        "free_disk_bytes_before_run": disk_free,
        "replaceable_existing_output_bytes": replaceable_bytes,
        "available_ram_bytes_before_run": available_ram,
        "memory_warning_threshold_fraction": 0.75,
        "memory_warning": warning,
        "memory_estimate": memory_estimate,
    }


def run_warmup(config: RunConfig) -> float:
    if config.warmup == 0:
        return 0.0
    cfg = SimpleNamespace(
        nx=config.n,
        ny=config.n,
        lambdas=config.wavelength,
    )
    first_z = next(iter(config.distances.values()))
    started = time.perf_counter()
    print(
        f"Running {config.warmup} unmeasured warmup(s) at z={first_z:g} m...",
        flush=True,
    )
    with torch.no_grad():
        for _ in range(config.warmup):
            field = torch.zeros(
                (config.n, config.n),
                dtype=torch.complex64,
                device=config.device,
            )
            propagator = AngularSpectrum(
                cfg,
                first_z,
                config.pitch,
                config.pitch,
                pad_factor=config.pad_factor,
            ).to(config.device)
            synchronize(config.device)
            result = propagator(field)
            synchronize(config.device)
            del result, propagator, field
    gc.collect()
    if config.device == "cuda":
        torch.cuda.empty_cache()
    return time.perf_counter() - started


def empty_result(config: RunConfig, label: str, z: float) -> dict[str, Any]:
    return {
        "n": config.n,
        "tile_size": None,
        "tile_count": None,
        "status": "not_started",
        "method": "full_asm",
        "label": label,
        "pad_factor": config.pad_factor,
        "distance_metres": z,
        "device": config.device,
        "input_read_seconds": None,
        "field_tensor_creation_seconds": None,
        "transfer_function_generation_seconds": None,
        "fft_propagation_seconds": None,
        "propagation_total_seconds": None,
        "output_save_seconds": None,
        "end_to_end_seconds": None,
        "baseline_rss_bytes": None,
        "peak_rss_bytes": None,
        "peak_additional_rss_bytes": None,
        "process_peak_rss_bytes": None,
        "cuda_peak_allocated_bytes": None,
        "output_file_bytes": None,
        "estimated_peak_working_bytes": estimated_memory(config)[
            "estimated_peak_working_bytes"
        ],
        "available_ram_bytes_before_run": int(psutil.virtual_memory().available),
        "rss_sample_interval_seconds": RSS_SAMPLE_INTERVAL_SECONDS,
        "rss_sample_count": None,
        "output_path": str(
            config.output_dir / f"full_asm_field_{label}.npy"
        ),
        "error_type": None,
        "error_message": None,
    }


def benchmark_plane(
    config: RunConfig,
    *,
    label: str,
    z: float,
) -> dict[str, Any]:
    """Benchmark one plane from file loading through output persistence."""
    result = empty_result(config, label, z)
    output_path = Path(result["output_path"])
    sampler = RssSampler(RSS_SAMPLE_INTERVAL_SECONDS)
    cfg = SimpleNamespace(
        nx=config.n,
        ny=config.n,
        lambdas=config.wavelength,
    )
    if config.device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    phase = None
    amplitude_array = None
    phase_tensor = None
    field = None
    propagator = None
    propagated = None
    propagated_numpy = None
    sampler.start()
    end_to_end_started = time.perf_counter()
    propagation_started: float | None = None
    try:
        section_started = time.perf_counter()
        phase = np.load(config.phase_path, allow_pickle=False)
        amplitude_array = np.load(config.amplitude_path, allow_pickle=False)
        amplitude = float(amplitude_array.reshape(-1)[0])
        result["input_read_seconds"] = time.perf_counter() - section_started

        section_started = time.perf_counter()
        with torch.no_grad():
            phase_tensor = torch.as_tensor(
                phase, dtype=torch.float32, device=config.device
            )
            field = (
                amplitude * torch.exp(1j * phase_tensor)
            ).to(torch.complex64)
        synchronize(config.device)
        result["field_tensor_creation_seconds"] = (
            time.perf_counter() - section_started
        )

        propagation_started = time.perf_counter()
        section_started = time.perf_counter()
        propagator = AngularSpectrum(
            cfg,
            z,
            config.pitch,
            config.pitch,
            pad_factor=config.pad_factor,
        ).to(config.device)
        synchronize(config.device)
        result["transfer_function_generation_seconds"] = (
            time.perf_counter() - section_started
        )

        with torch.no_grad():
            synchronize(config.device)
            section_started = time.perf_counter()
            propagated = propagator(field)
            synchronize(config.device)
            result["fft_propagation_seconds"] = (
                time.perf_counter() - section_started
            )
        result["propagation_total_seconds"] = (
            time.perf_counter() - propagation_started
        )

        section_started = time.perf_counter()
        propagated_numpy = propagated.detach().cpu().numpy()
        np.save(output_path, propagated_numpy, allow_pickle=False)
        result["output_save_seconds"] = time.perf_counter() - section_started
        result["output_file_bytes"] = output_path.stat().st_size
        result["status"] = "success"
    except Exception as error:
        result["status"] = "out_of_memory" if is_memory_error(error) else "error"
        result["error_type"] = type(error).__name__
        result["error_message"] = str(error)
        if propagation_started is not None:
            result["propagation_total_seconds"] = (
                time.perf_counter() - propagation_started
            )
    finally:
        result["end_to_end_seconds"] = time.perf_counter() - end_to_end_started
        try:
            sampler.stop()
        except BaseException as sampler_error:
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

        # Drop all full-grid arrays before the next plane establishes baseline.
        propagated_numpy = None
        propagated = None
        propagator = None
        field = None
        phase_tensor = None
        phase = None
        amplitude_array = None
        gc.collect()
        if config.device == "cuda":
            torch.cuda.empty_cache()

    return result


def compare_fields_chunked(
    config: RunConfig,
    *,
    label: str,
) -> dict[str, Any]:
    """Compare full and tiled complex fields without a full-size difference."""
    full_path = config.output_dir / f"full_asm_field_{label}.npy"
    tiled_path = config.tiled_dir / f"shifted_field_{label}.npy"
    if not tiled_path.is_file():
        return {
            "status": "missing_tiled_output",
            "label": label,
            "full_asm_path": str(full_path),
            "tiled_path": str(tiled_path),
        }

    full = np.load(full_path, mmap_mode="r", allow_pickle=False)
    tiled = np.load(tiled_path, mmap_mode="r", allow_pickle=False)
    expected_shape = (config.n, config.n)
    if full.shape != expected_shape or tiled.shape != expected_shape:
        raise ValueError(
            f"comparison shape mismatch: full={full.shape}, tiled={tiled.shape}, "
            f"expected={expected_shape}"
        )
    if full.dtype.kind != "c" or tiled.dtype.kind != "c":
        raise TypeError(
            f"comparison inputs must be complex: full={full.dtype}, "
            f"tiled={tiled.dtype}"
        )

    field_difference_squared = 0.0
    field_reference_squared = 0.0
    intensity_difference_squared = 0.0
    intensity_reference_squared = 0.0
    maximum_absolute_error = 0.0
    full_output_intensity = 0.0
    tiled_output_intensity = 0.0

    for row_start in range(0, config.n, config.compare_chunk_rows):
        row_stop = min(row_start + config.compare_chunk_rows, config.n)
        full_chunk = np.asarray(full[row_start:row_stop])
        tiled_chunk = np.asarray(tiled[row_start:row_stop])
        difference = full_chunk - tiled_chunk
        absolute_difference = np.abs(difference)
        field_difference_squared += float(
            np.sum(absolute_difference**2, dtype=np.float64)
        )
        field_reference_squared += float(
            np.sum(np.abs(full_chunk) ** 2, dtype=np.float64)
        )
        maximum_absolute_error = max(
            maximum_absolute_error,
            float(np.max(absolute_difference)),
        )

        full_intensity = np.abs(full_chunk) ** 2
        tiled_intensity = np.abs(tiled_chunk) ** 2
        intensity_difference = full_intensity - tiled_intensity
        intensity_difference_squared += float(
            np.sum(intensity_difference**2, dtype=np.float64)
        )
        intensity_reference_squared += float(
            np.sum(full_intensity**2, dtype=np.float64)
        )
        full_output_intensity += float(
            np.sum(full_intensity, dtype=np.float64)
        )
        tiled_output_intensity += float(
            np.sum(tiled_intensity, dtype=np.float64)
        )

    input_total_intensity = float(
        config.n**2
        * float(
            np.load(config.amplitude_path, allow_pickle=False).reshape(-1)[0]
        )
        ** 2
    )
    return {
        "status": "success",
        "label": label,
        "full_asm_path": str(full_path),
        "tiled_path": str(tiled_path),
        "chunk_rows": config.compare_chunk_rows,
        "complex_field_relative_l2_error": math.sqrt(
            field_difference_squared
            / max(field_reference_squared, 1e-24)
        ),
        "intensity_relative_l2_error": math.sqrt(
            intensity_difference_squared
            / max(intensity_reference_squared, 1e-24)
        ),
        "maximum_complex_field_absolute_error": maximum_absolute_error,
        "input_total_intensity": input_total_intensity,
        "full_asm_output_total_intensity": full_output_intensity,
        "tiled_output_total_intensity": tiled_output_intensity,
        "full_asm_output_to_input_intensity_ratio": (
            full_output_intensity / input_total_intensity
        ),
        "tiled_output_to_input_intensity_ratio": (
            tiled_output_intensity / input_total_intensity
        ),
        "tiled_to_full_output_total_intensity_ratio": (
            tiled_output_intensity / max(full_output_intensity, 1e-24)
        ),
    }


def json_config(config: RunConfig) -> dict[str, Any]:
    value = asdict(config)
    for key in ("phase_path", "amplitude_path", "output_dir", "tiled_dir"):
        value[key] = str(value[key])
    return value


def write_json_atomic(path: Path, value: dict[str, Any]) -> None:
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    with temporary_path.open("w", encoding="utf-8") as file:
        json.dump(value, file, indent=2, ensure_ascii=False, allow_nan=False)
    temporary_path.replace(path)


def write_csv(path: Path, results: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for result in results:
            writer.writerow({key: result.get(key) for key in CSV_FIELDS})


def print_memory_estimate(
    validation: dict[str, Any],
) -> None:
    estimate = validation["memory_estimate"]
    print("Theoretical array capacities:")
    print(
        "  input phase float32        : "
        f"{format_bytes(estimate['phase_float32_bytes'])}"
    )
    print(
        "  input field complex64      : "
        f"{format_bytes(estimate['input_field_complex64_bytes'])}"
    )
    print(
        "  one padded real array      : "
        f"{format_bytes(estimate['one_padded_real_float32_array_bytes'])}"
    )
    print(
        "  one padded complex array   : "
        f"{format_bytes(estimate['one_padded_complex64_array_bytes'])}"
    )
    print(
        "  estimated peak working set : "
        f"{format_bytes(estimate['estimated_peak_working_bytes'])}"
    )
    print(
        "  available RAM now          : "
        f"{format_bytes(validation['available_ram_bytes_before_run'])}"
    )
    if validation["memory_warning"]:
        print(
            "WARNING: estimated working memory is at least 75% of currently "
            "available RAM. The process may fail or cause heavy swapping.",
            flush=True,
        )


def main() -> None:
    config = parse_args()
    validation = validate_inputs(config)
    print(
        f"Full ASM benchmark: N={config.n}, PAD_FACTOR={config.pad_factor}, "
        f"device={config.device}"
    )
    print(f"Phase: {config.phase_path}")
    print(f"Amplitude: {config.amplitude_path}")
    print_memory_estimate(validation)
    print(
        "RSS comparison is valid only when full ASM and out-of-core ASM are "
        "run in independent Python processes."
    )
    print(
        "The 1 ms RSS sampler may miss a very short-lived allocation peak. "
        "An OS kill caused by exhaustion cannot be caught or written to JSON."
    )

    warmup_seconds = run_warmup(config)
    if config.warmup:
        print(f"Warmup completed in {warmup_seconds:.6f} s")

    csv_path = config.output_dir / "benchmark_results.csv"
    summary_path = config.output_dir / "run_summary.json"
    summary: dict[str, Any] = {
        "config": json_config(config),
        "input_validation": validation,
        "numerical_model": {
            "implementation": "optics.propagation.AngularSpectrum",
            "field": "amplitude * exp(1j * phase)",
            "frequency_grid_dtype": "torch default dtype (float32 here)",
            "transfer_function_dtype": "complex64 for float32 frequency grid",
            "evanescent_handling": (
                "negative wavelength^-2 - fx^2 - fy^2 is clamped to zero, "
                "matching optics.propagation.AngularSpectrum"
            ),
            "padding": "centered zero padding followed by central N x N crop",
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
            "process_isolation_requirement": (
                "Run this script and archive/examples/tiled_shifted_asm_out_of_core.py in "
                "independent Python processes when comparing RSS."
            ),
        },
        "timing_measurement": {
            "clock": "time.perf_counter",
            "input_read_seconds": "full np.load of phase and amplitude",
            "field_tensor_creation_seconds": (
                "host/device tensor creation and amplitude * exp(1j * phase)"
            ),
            "transfer_function_generation_seconds": (
                "AngularSpectrum construction, buffer creation, and device move"
            ),
            "fft_propagation_seconds": (
                "AngularSpectrum.forward including padding, FFT, transfer "
                "multiplication, inverse FFT, and center crop"
            ),
            "propagation_total_seconds": (
                "transfer-function generation plus propagation kernel"
            ),
            "output_save_seconds": (
                "device-to-host conversion and np.save persistence"
            ),
            "end_to_end_seconds": (
                "full input loading through completed output-file save"
            ),
            "cuda_synchronization": (
                "torch.cuda.synchronize before and after timed CUDA kernels"
            ),
        },
        "software": {
            "python": sys.version,
            "numpy": np.__version__,
            "torch": torch.__version__,
            "psutil": psutil.__version__,
        },
        "warmup": {
            "count": config.warmup,
            "elapsed_seconds": warmup_seconds,
            "included_in_benchmark_timings": False,
            "note": (
                "Warmup can affect process_peak_rss_bytes because ru_maxrss "
                "covers the process lifetime, but it is excluded from sampled "
                "per-plane baseline/peak intervals."
            ),
        },
        "oom_handling": {
            "python_memory_errors_are_recorded": True,
            "os_forced_termination_is_catchable": False,
            "method_is_not_tiled_or_changed_to_avoid_oom": True,
        },
        "results": [],
        "tiled_comparisons": [],
    }
    write_json_atomic(summary_path, summary)
    write_csv(csv_path, [])

    for label, z in config.distances.items():
        print(f"\nBenchmarking {label}, z={z:g} m...", flush=True)
        result = benchmark_plane(config, label=label, z=z)
        summary["results"].append(result)
        write_csv(csv_path, summary["results"])
        write_json_atomic(summary_path, summary)
        print(
            f"{label}: status={result['status']}, "
            f"end-to-end={result['end_to_end_seconds']:.6f} s, "
            f"kernel={result['fft_propagation_seconds']}, "
            f"baseline RSS={format_bytes(result['baseline_rss_bytes'])}, "
            f"peak RSS={format_bytes(result['peak_rss_bytes'])}, "
            f"additional={format_bytes(result['peak_additional_rss_bytes'])}",
            flush=True,
        )

    # Comparison intentionally occurs after every benchmark measurement.
    if config.compare_tiled:
        for result in summary["results"]:
            if result["status"] != "success":
                continue
            comparison = compare_fields_chunked(
                config,
                label=result["label"],
            )
            summary["tiled_comparisons"].append(comparison)
            print(
                f"Comparison {result['label']}: {comparison['status']}",
                flush=True,
            )
        write_json_atomic(summary_path, summary)

    print(f"\nSaved to: {config.output_dir}")
    print(f"CSV: {csv_path}")
    print(f"JSON: {summary_path}")


if __name__ == "__main__":
    main()
