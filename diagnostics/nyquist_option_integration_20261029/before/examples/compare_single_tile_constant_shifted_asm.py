"""Compare full ASM (FFT512) with one-input-tile shifted ASM (FFT128).

Run from the project root:
    .venv/bin/python examples/compare_single_tile_constant_shifted_asm.py

Tile coordinates are zero-based (row, column). Only tile (1, 1) transmits:
amplitude=1, phase=1 rad inside; complex field=0 outside. A constant phase
rotation does not change any propagated intensity in this experiment.
Historical boundary rules are process-local diagnostic overrides. Production
source files and saved optimization results are not modified.
"""
from __future__ import annotations

from contextlib import nullcontext
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
import optics.shifted_asm as shifted
from optics.propagation import AngularSpectrum

N = 256
TILE_SIZE = 64
INPUT_TILE = (1, 1)
INPUT_AMPLITUDE = 1.0
INPUT_PHASE_RADIANS = 1.0
PITCH = 10e-6
WAVELENGTH = 633e-9
FULL_PAD_FACTOR = 2
TILE_PAD_FACTOR = 2
DISTANCES = (0.03, 0.05)
SWEEP_DISTANCES = (0.0001, 0.001, 0.003, 0.01, 0.03, 0.05, 0.1, 0.3)
BOUNDARY_RULES = ("inclusive", "half_weight", "strict")
OUTPUT_DIR = PROJECT_ROOT / "outputs" / Path(__file__).stem


def tile_slice(row, column):
    return (slice(row*TILE_SIZE, (row+1)*TILE_SIZE),
            slice(column*TILE_SIZE, (column+1)*TILE_SIZE))


def make_input_field(phase=INPUT_PHASE_RADIANS):
    field = torch.zeros((N, N), dtype=torch.complex64)
    field[tile_slice(*INPUT_TILE)] = INPUT_AMPLITUDE * complex(
        math.cos(phase), math.sin(phase)
    )
    return field


def legacy_mask(rule):
    def mask(fx, fy, **kw):
        rad = kw["wavelength"]**-2 - fx.square() - fy.square()
        propagating = rad > 0
        fz = torch.where(propagating, rad.clamp(min=0).sqrt(), torch.ones_like(rad))
        gx = kw["shift_x"] - kw["z"] * fx / fz
        gy = kw["shift_y"] - kw["z"] * fy / fz
        s = fx.shape[0] * kw["pitch"] / 2
        if rule == "inclusive":
            return propagating & (gx.abs() <= s) & (gy.abs() <= s)
        if rule == "strict":
            return propagating & (gx.abs() < s) & (gy.abs() < s)
        raise ValueError(rule)
    return mask


def full_propagation(field, z):
    cfg = SimpleNamespace(nx=N, ny=N, lambdas=WAVELENGTH)
    model = AngularSpectrum(cfg, z, PITCH, PITCH, pad_factor=FULL_PAD_FACTOR)
    output = model(field)
    size = N * FULL_PAD_FACTOR
    offset = (size-N)//2
    padded = field.new_zeros((size, size))
    padded[offset:offset+N, offset:offset+N] = field
    output_padded = torch.fft.ifft2(torch.fft.fft2(padded) * model.otf)
    torch.testing.assert_close(output, output_padded[offset:offset+N, offset:offset+N])
    return output, output_padded


def one_input_to_all_outputs(field, z, rule):
    output = torch.zeros_like(field)
    input_tile = field[tile_slice(*INPUT_TILE)]
    context = (nullcontext() if rule == "half_weight" else
               patch.object(shifted, "shifted_asm_bandlimit_mask", legacy_mask(rule)))
    with context:
        for row in range(N//TILE_SIZE):
            for col in range(N//TILE_SIZE):
                output[tile_slice(row, col)] = shifted.shifted_asm_tile(
                    input_tile, wavelength=WAVELENGTH, z=z, pitch=PITCH,
                    shift_x=(row-INPUT_TILE[0])*TILE_SIZE*PITCH,
                    shift_y=(col-INPUT_TILE[1])*TILE_SIZE*PITCH,
                    pad_factor=TILE_PAD_FACTOR, bandlimit=True,
                )
    return output


def relative_error(value, reference):
    return float(torch.linalg.vector_norm(value-reference) /
                 torch.linalg.vector_norm(reference).clamp_min(1e-20))


def measure(value, reference, field):
    intensity = value.abs().square()
    source_support = field.abs() > 0
    return dict(
        output_energy=float(intensity.sum()),
        output_input_energy=float(intensity.sum()/field.abs().square().sum()),
        mean_intensity=float(intensity.mean()), peak_intensity=float(intensity.max()),
        field_relative_error=relative_error(value, reference),
        intensity_relative_error=relative_error(intensity, reference.abs().square()),
        energy_inside_input_footprint=float(intensity[source_support].sum()),
        energy_outside_input_footprint=float(intensity[~source_support].sum()),
    )


def tile_measurements(fields):
    rows = []
    for row in range(N//TILE_SIZE):
        for col in range(N//TILE_SIZE):
            s = tile_slice(row, col)
            item = dict(row=row, column=col,
                        shift_row_pixels=(row-INPUT_TILE[0])*TILE_SIZE,
                        shift_column_pixels=(col-INPUT_TILE[1])*TILE_SIZE)
            ref = fields["full_ASM"][s]
            for mode, value in fields.items():
                intensity = value[s].abs().square()
                item[mode+"_energy"] = float(intensity.sum())
                item[mode+"_mean"] = float(intensity.mean())
                item[mode+"_field_error"] = relative_error(value[s], ref)
            rows.append(item)
    return rows


def scientific_figures(folder, fields, z):
    modes = ("full_ASM", "inclusive", "half_weight")
    titles = ("Full ASM (FFT512)", "Shifted ASM: boundary 1", "Shifted ASM: boundary 1/2")
    intensities = {m: fields[m].abs().square().numpy() for m in modes}
    vmax = max(float(i.max()) for i in intensities.values())
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    for ax, mode, title in zip(axes, modes, titles):
        im = ax.imshow(intensities[mode], cmap="gray", vmin=0, vmax=vmax)
        ax.set_title(title); ax.set_xlabel("column [pixel]"); ax.set_ylabel("row [pixel]")
        for edge in (63.5, 127.5, 191.5):
            ax.axhline(edge, color="tab:blue", alpha=.3, lw=.5)
            ax.axvline(edge, color="tab:blue", alpha=.3, lw=.5)
    fig.colorbar(im, ax=axes, shrink=.8, label="Intensity (same scale)")
    fig.suptitle(f"Single input tile (1,1), z = {z:g} m")
    fig.savefig(folder/"comparison_linear.png", dpi=160); plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    for ax, mode, title in zip(axes, modes, titles):
        im = ax.imshow(np.maximum(intensities[mode], 1e-8), cmap="magma", norm=LogNorm(1e-6, vmax))
        ax.set_title(title); ax.set_xlabel("column [pixel]"); ax.set_ylabel("row [pixel]")
    fig.colorbar(im, ax=axes, shrink=.8, label="Intensity (log, same scale)")
    fig.savefig(folder/"comparison_log.png", dpi=160); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for ax, row in zip(axes, (96, 160)):
        for mode, title, color in zip(modes, ("Full ASM", "Boundary 1", "Boundary 1/2"), ("#145DA0", "#B33D33", "#0F766E")):
            ax.plot(intensities[mode][row], label=title, color=color, lw=1.5)
        ax.set(xlabel="column [pixel]", ylabel="Intensity", title=f"Output row = {row}")
        ax.grid(alpha=.2); ax.legend()
    fig.savefig(folder/"cross_sections.png", dpi=160); plt.close(fig)

    fig, axes = plt.subplots(3, 3, figsize=(10, 9), layout="constrained")
    selected = ((1,1), (1,2), (2,2))
    for i, coordinate in enumerate(selected):
        arrays = [intensities[m][tile_slice(*coordinate)] for m in modes]
        localmax = max(float(a.max()) for a in arrays)
        for j, (data, title) in enumerate(zip(arrays, titles)):
            axes[i,j].imshow(data, cmap="gray", vmin=0, vmax=localmax)
            axes[i,j].set_title(title if i==0 else "")
            axes[i,j].set_xlabel(f"tile {coordinate}; mean={data.mean():.4g}")
            axes[i,j].set_xticks([]); axes[i,j].set_yticks([])
    fig.savefig(folder/"selected_tiles.png", dpi=160); plt.close(fig)


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    sources = [PROJECT_ROOT/"optics/shifted_asm.py", PROJECT_ROOT/"optics/propagation.py"]
    hashes = {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    original_mask = shifted.shifted_asm_bandlimit_mask
    field = make_input_field()
    assert int(torch.count_nonzero(field)) == TILE_SIZE**2
    np.save(OUTPUT_DIR/"input_field.npy", field.numpy())
    np.save(OUTPUT_DIR/"input_amplitude.npy", field.abs().numpy())
    phase = torch.zeros((N,N)); phase[tile_slice(*INPUT_TILE)] = INPUT_PHASE_RADIANS
    np.save(OUTPUT_DIR/"input_phase_radians.npy", phase.numpy())
    report = dict(parameters=dict(n=N, tile_size=TILE_SIZE, input_tile_zero_based=INPUT_TILE,
        pitch_metres=PITCH, wavelength_metres=WAVELENGTH, input_amplitude=INPUT_AMPLITUDE,
        input_phase_radians=INPUT_PHASE_RADIANS, field_outside_input_tile=0,
        full_fft_size=N*FULL_PAD_FACTOR, tile_fft_size=TILE_SIZE*TILE_PAD_FACTOR,
        main_distances_metres=DISTANCES, sweep_distances_metres=SWEEP_DISTANCES,
        input_energy=float(field.abs().square().sum()), device="cpu", dtype=str(field.dtype),
        full_ASM_transfer_phase_dtype="production AngularSpectrum (float32)",
        shifted_ASM_transfer_phase_dtype="production shifted_asm_tile (float64)",
        torch_version=torch.__version__), cases=[], production_source_sha256=hashes)
    for z in sorted(set(DISTANCES+SWEEP_DISTANCES)):
        reference, reference_padded = full_propagation(field, z)
        torch.testing.assert_close(reference_padded.abs().square().sum(),
                                   field.abs().square().sum(), rtol=2e-6, atol=2e-3)
        fields = {"full_ASM":reference}
        for rule in BOUNDARY_RULES:
            fields[rule] = one_input_to_all_outputs(field, z, rule)
        case = dict(z_metres=z,
                    full_padded_output_input_energy=float(reference_padded.abs().square().sum()/field.abs().square().sum()),
                    methods={mode:measure(v, reference, field) for mode,v in fields.items()},
                    tiles=tile_measurements(fields))
        if z in DISTANCES:
            folder=OUTPUT_DIR/f"z_{z:g}"; folder.mkdir(exist_ok=True)
            # Precision control only: the requested reference remains the
            # usual production AngularSpectrum above, with its FFT512.
            size = N * FULL_PAD_FACTOR
            offset = (size-N)//2
            padded = field.new_zeros((size,size))
            padded[offset:offset+N,offset:offset+N] = field
            fx,fy = shifted.shifted_asm_frequency_grid(size,PITCH)
            fz=(WAVELENGTH**-2-fx.square()-fy.square()).clamp(min=0).sqrt()
            h64=torch.exp(2j*math.pi*z*fz).to(field.dtype)
            double_phase_field=torch.fft.ifft2(torch.fft.fft2(padded)*h64)[offset:offset+N,offset:offset+N]
            case["precision_control"] = dict(
                full_float64_phase_output_input_energy=float(double_phase_field.abs().square().sum()/field.abs().square().sum()),
                production_full_field_relative_difference=relative_error(reference,double_phase_field),
                production_full_intensity_relative_difference=relative_error(reference.abs().square(),double_phase_field.abs().square()),
            )
            np.save(folder/"precision_control_full_float64_phase_field.npy",double_phase_field.numpy())
            for mode,v in fields.items():
                np.save(folder/f"{mode}_field.npy",v.numpy())
                np.save(folder/f"{mode}_intensity.npy",v.abs().square().numpy())
            np.save(folder/"full_ASM_padded_field_512.npy",reference_padded.numpy())
            scientific_figures(folder, fields, z)
            with (folder/"tile_metrics.csv").open("w",newline="") as f:
                writer=csv.DictWriter(f,fieldnames=list(case["tiles"][0]));writer.writeheader();writer.writerows(case["tiles"])
        report["cases"].append(case)
        print(z, {m:round(v["output_input_energy"],6) for m,v in case["methods"].items()}, flush=True)
    # A global constant phase must not change the measured intensity.
    zero_phase = one_input_to_all_outputs(make_input_field(0.), DISTANCES[0], "half_weight")
    one_phase = one_input_to_all_outputs(field, DISTANCES[0], "half_weight")
    torch.testing.assert_close(zero_phase.abs().square(), one_phase.abs().square(), rtol=2e-5, atol=2e-6)
    report["constant_phase_intensity_check"] = "passed"
    assert shifted.shifted_asm_bandlimit_mask is original_mask
    for p in sources:
        assert hashlib.sha256(p.read_bytes()).hexdigest() == hashes[str(p)]
    report["production_sources_unchanged"] = True
    (OUTPUT_DIR/"results.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout="constrained")
    for mode,title,color in [("full_ASM","Full ASM","#145DA0"),("inclusive","Boundary 1","#B33D33"),("half_weight","Boundary 1/2","#0F766E")]:
        distances=[r["z_metres"] for r in report["cases"]]
        axes[0].semilogx(distances,[r["methods"][mode]["output_input_energy"] for r in report["cases"]],"o-",label=title,color=color)
        if mode!="full_ASM":axes[1].semilogx(distances,[r["methods"][mode]["field_relative_error"] for r in report["cases"]],"o-",label=title,color=color)
    axes[0].set(xlabel="z [m]",ylabel="Output256 energy / input energy")
    axes[1].set(xlabel="z [m]",ylabel="Complex-field relative error to Full ASM")
    for ax in axes:ax.legend();ax.grid(alpha=.2)
    fig.savefig(OUTPUT_DIR/"distance_sweep.png",dpi=160);plt.close(fig)
    print("Saved to",OUTPUT_DIR,flush=True)


if __name__ == "__main__":
    main()
