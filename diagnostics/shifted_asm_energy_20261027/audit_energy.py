"""Read-only audit of the production propagators; no optimization is rerun.

Run with incoherent_cgh/.venv/bin/python <this file> from any directory.
Boundary variants are diagnostic monkeypatches restored before exit.
"""
from pathlib import Path
import json
import sys
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import optics.shifted_asm as asm
from optics.shifted_asm_patch import propagate_to_patch
from optics.tiled_shifted_asm_sequential import SequentialTiledShiftedAngularSpectrum
from optics.propagation import AngularSpectrum
from types import SimpleNamespace

PARAMS = dict(wavelength=633e-9, z=0.03, pitch=10e-6)
ORIGINAL_MASK = asm.shifted_asm_bandlimit_mask


def boundary_mask(mode):
    def mask(fx, fy, **kwargs):
        result = ORIGINAL_MASK(fx, fy, **kwargs).to(torch.float64)
        fz = (kwargs["wavelength"] ** -2 - fx**2 - fy**2).clamp(min=0).sqrt()
        half = fx.shape[0] * kwargs["pitch"] / 2
        for freq, shift in [(fx, kwargs["shift_x"]), (fy, kwargs["shift_y"])]:
            edge = torch.isclose(
                (shift - kwargs["z"] * freq / fz).abs(),
                torch.tensor(half, dtype=torch.float64), atol=1e-14, rtol=0,
            )
            result *= torch.where(edge, 0.5 if mode == "half" else 0.0, 1.0)
        return result
    return mask


def energy(u):
    return u.abs().square().sum().item()


def tiled(u, pad):
    return asm.tiled_shifted_asm(u, tile_size=64, pad_factor=pad, **PARAMS)


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    torch.manual_seed(42)
    fields = {"uniform_zero_phase": torch.ones((256, 256), dtype=torch.complex128)}
    fields["uniform_random_phase"] = torch.exp(2j * torch.pi * torch.rand((256, 256), dtype=torch.float64))
    sources = {}
    for name in ["fixed", "random"]:
        folder = ROOT / "outputs" / f"inverseAwithtile_{name}_patch"
        phase = torch.tensor(np.load(folder / "phase_hologram.npy"), dtype=torch.float64)
        amplitude = float(np.load(folder / "optimized_amplitude.npy").item())
        fields[name] = amplitude * torch.exp(1j * phase)
        sources[name] = {"directory": str(folder), "amplitude": amplitude,
                         "run_config": json.loads((folder / "run_config.json").read_text())}

    result = {"parameters": PARAMS, "n": 256, "tile": 64, "dtype": "complex128",
              "energy_definition": "sum(abs(U)**2); common pitch**2 cancels in ratios",
              "sources": sources, "propagation": [], "patches": []}
    images = {}
    for name, u in fields.items():
        refs = [asm.shifted_asm_tile(u, shift_x=0., shift_y=0., pad_factor=p,
                                    bandlimit=False, **PARAMS) for p in [2, 4]]
        ref = refs[1]
        images[(name, "reference")] = ref.abs().square().numpy()
        reference = {"case": name, "method": "full_ASM_float64_phase", "fft_size": 1024,
                     "energy_ratio": energy(ref) / energy(u),
                     "field_relative_change_512_to_1024": float(torch.linalg.vector_norm(ref - refs[0]) / torch.linalg.vector_norm(ref))}
        result["propagation"].append(reference)
        for pad in [2, 3, 4, 8]:
            v = tiled(u, pad)
            row = {"case": name, "method": "production_tiled", "pad_factor": pad,
                   "energy_ratio": energy(v) / energy(u),
                   "field_relative_error_to_full_1024": float(torch.linalg.vector_norm(v-ref) / torch.linalg.vector_norm(ref)),
                   "mean_intensity": v.abs().square().mean().item()}
            if pad == 2:
                saved = ROOT / "outputs" / f"inverseAwithtile_{name}_patch" / "reconstructed_A.npy"
                if saved.exists():
                    row["max_intensity_difference_from_saved_float32"] = float(np.max(np.abs(v.abs().square().numpy() - np.load(saved))))
                images[(name, "tile_pad2")] = v.abs().square().numpy()
            if pad == 8:
                images[(name, "tile_pad8")] = v.abs().square().numpy()
            result["propagation"].append(row)
            print(row, flush=True)

    u = fields["uniform_zero_phase"]
    for mode in ["inclusive", "exclusive", "half"]:
        mask = ORIGINAL_MASK if mode == "inclusive" else boundary_mask(mode)
        with patch.object(asm, "shifted_asm_bandlimit_mask", mask):
            v = tiled(u, 2)
            result["propagation"].append({"case": "uniform_zero_phase", "method": "diagnostic_boundary_" + mode,
                                          "energy_ratio": energy(v) / energy(u)})
            for top, left in [(64,64), (65,65), (63,63), (96,96), (64,65)]:
                v = propagate_to_patch(u, top, left, tile_size=64, patch_size=64, **PARAMS)
                result["patches"].append({"boundary": mode, "top": top, "left": left,
                                          "mean_intensity": v.abs().square().mean().item()})

    # Independent existing class path and original float32 path.
    seq = SequentialTiledShiftedAngularSpectrum(256, 64, **PARAMS)
    result["float32_uniform_energy_ratio"] = energy(seq(u.to(torch.complex64))) / energy(u)
    v = tiled(fields["random"], 2)
    result["sequential_vs_function_max_field_difference"] = float((seq(fields["random"])-v).abs().max())
    legacy = AngularSpectrum(SimpleNamespace(nx=256,ny=256,lambdas=633e-9), .03, 1e-5, 1e-5)
    result["legacy_full_ASM_energy_ratios"] = {name: energy(legacy(field.to(torch.complex64))) / energy(field)
                                               for name, field in fields.items()}
    # Fixed global FFT domain: tiled propagation with no shift-dependent mask
    # must agree with a single global FFT on that same lattice (512 x 512).
    u = fields["random"]
    v = asm.tiled_shifted_asm(u, tile_size=64, pad_factor=8, bandlimit=False, **PARAMS)
    ref = asm.shifted_asm_tile(u, shift_x=0., shift_y=0., pad_factor=2, bandlimit=False, **PARAMS)
    result["shared_512_grid_no_bandlimit_relative_field_error"] = float(torch.linalg.vector_norm(v-ref)/torch.linalg.vector_norm(ref))
    (OUT / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    fig, axes = plt.subplots(3, 3, figsize=(11, 10), constrained_layout=True)
    for row, name in enumerate(["uniform_zero_phase", "fixed", "random"]):
        vmax = max(float(images[(name, method)].max()) for method in ["reference", "tile_pad2", "tile_pad8"])
        for col, method in enumerate(["reference", "tile_pad2", "tile_pad8"]):
            im = axes[row,col].imshow(images[(name,method)], cmap="magma", vmin=0, vmax=vmax)
            axes[row,col].set_title(f"{name}: {method}", fontsize=10)
            axes[row,col].axis("off")
        fig.colorbar(im, ax=axes[row,:], shrink=.7, label="Intensity (same scale per row)")
    fig.savefig(OUT / "intensity_comparison.png", dpi=150)
    plt.close(fig)
    print(json.dumps({k:v for k,v in result.items() if k not in ["sources","propagation"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
