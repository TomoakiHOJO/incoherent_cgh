"""All 16 input tiles -> all 16 output tiles using shifted band-limited ASM.

Run from project root: python examples/tiled_shifted_asm.py

Set VERSION to 1 for the single-plane hologram or 2 for the two-plane
hologram before running the script.
"""
from pathlib import Path
from types import SimpleNamespace
import sys
import matplotlib.pyplot as plt
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from optics.experiment_utils import get_output_directory
from optics.image_utils import load_target_intensity
from optics.propagation import AngularSpectrum
from optics.shifted_asm import shifted_asm_tile

# Select the hologram version here: 1 = one plane, 2 = two planes.
VERSION = 2

N = 256
TILE = 64
PITCH = 10e-6
WAVELENGTH = 633e-9
PAD_FACTOR = 2
BANDLIMIT = True
MASK_TYPE = "soft"  # "hard", "soft", or "inward"
BOUNDARY_WEIGHT = 0.50  # hard only: 0, 0.5, or 1
MASK_DELTA_PIXELS = 16.0  # soft/inward half width in gradient/pitch units
NYQUIST_AVERAGE = True  # opt in to averaging +/- Nyquist endpoints

# Absolute intensity-difference display range.
# Use the same values for every plane to compare colors quantitatively.
INTENSITY_DIFFERENCE_VMIN = 0.0
INTENSITY_DIFFERENCE_VMAX = 1

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

VERSION_SETTINGS = {
    1: {
        "data_dir": PROJECT_ROOT / "outputs" / "inverseAwithtile_random_patch2",
        "distances": {"pepper": 0.03},
    },
    2: {
        "data_dir": PROJECT_ROOT / "outputs" / "inverseAandBwithtile_random_patch2",
        "distances": {"pepper": 0.03, "mandrill": 0.05},
    },
}

if VERSION not in VERSION_SETTINGS:
    raise ValueError(f"VERSION must be 1 or 2, got {VERSION}")

DATA_DIR = VERSION_SETTINGS[VERSION]["data_dir"]
DISTANCES = VERSION_SETTINGS[VERSION]["distances"]
TARGET_IMAGE_PATHS = {
    "pepper": PROJECT_ROOT / "data" / "targets" / "pepper.tiff",
    "mandrill": PROJECT_ROOT / "data" / "targets" / "mandrill.tiff",
}
OUTPUT_DIR = get_output_directory(PROJECT_ROOT, __file__) / f"version_{VERSION}"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def tiles():
    return [(r, c, slice(r*TILE,(r+1)*TILE),slice(c*TILE,(c+1)*TILE))
            for r in range(N//TILE) for c in range(N//TILE)]


def assemble_shifted(field: torch.Tensor, z: float) -> torch.Tensor:
    pieces = tiles()
    out = torch.zeros_like(field)
    # Separate input and output loops to make each of 256 contributions explicit.
    with torch.no_grad():
        for k, (out_r, out_c, out_rs, out_cs) in enumerate(pieces):
            target = torch.zeros((TILE, TILE), dtype=field.dtype, device=field.device)
            for in_r, in_c, in_rs, in_cs in pieces:
                dx = (out_r - in_r)*TILE*PITCH
                dy = (out_c - in_c)*TILE*PITCH
                target += shifted_asm_tile(
                    field[in_rs, in_cs], wavelength=WAVELENGTH, z=z,
                    pitch=PITCH, shift_x=dx, shift_y=dy,
                    pad_factor=PAD_FACTOR, bandlimit=BANDLIMIT,
                    mask_type=MASK_TYPE,
                    boundary_weight=BOUNDARY_WEIGHT,
                    mask_delta_pixels=MASK_DELTA_PIXELS,
                    nyquist_average=NYQUIST_AVERAGE,
                )
            out[out_rs, out_cs] = target
            print(f"z={z:.2f} m: output tile {k+1}/{len(pieces)}", flush=True)
    return out


def main():
    phase_path = DATA_DIR / "phase_hologram.npy"
    amplitude_path = DATA_DIR / "optimized_amplitude.npy"
    for path in (phase_path, amplitude_path):
        if not path.is_file():
            raise FileNotFoundError(f"Missing: {path}")

    phase = np.load(phase_path, allow_pickle=False)
    if phase.shape != (N,N):
        raise ValueError(f"Expected phase (256,256); got {phase.shape}")

    amplitude_array = np.load(amplitude_path, allow_pickle=False)
    if amplitude_array.size != 1:
        raise ValueError(
            f"Expected one amplitude value; got shape {amplitude_array.shape}"
        )
    amplitude = float(amplitude_array.reshape(-1)[0])

    phi = torch.as_tensor(phase, dtype=torch.float32, device=DEVICE)
    field = (amplitude * torch.exp(1j*phi)).to(torch.complex64)
    print(f"Version: {VERSION} ({len(DISTANCES)} plane(s))")
    print(f"Data directory: {DATA_DIR}")
    print(f"SLM amplitude: {amplitude:.6f}")
    cfg = SimpleNamespace(nx=N, ny=N, lambdas=WAVELENGTH)

    for label,z in DISTANCES.items():
        with torch.no_grad():
            # Reference matches the original inverse optimization numerical model.
            ref = AngularSpectrum(cfg,z,PITCH,PITCH).to(DEVICE)(field)
            tiled = assemble_shifted(field,z)
            ref_np = ref.cpu().numpy()
            tiled_np = tiled.cpu().numpy()
        error_field = np.linalg.norm(tiled_np-ref_np) / max(np.linalg.norm(ref_np),1e-12)
        ref_i = np.abs(ref_np)**2
        tiled_i = np.abs(tiled_np)**2
        target_i = load_target_intensity(
            TARGET_IMAGE_PATHS[label],
            N,
            "cpu",
            channel="red",
            normalization=None,
        ).numpy()
        mse_full_target = np.mean(
            (ref_i.astype(np.float64) - target_i.astype(np.float64)) ** 2
        )
        print(f"{label}: Full ASM vs Target MSE={mse_full_target:.8g}")

        input_i = torch.abs(field)**2

        power_input = input_i.sum().item()
        power_ref = ref_i.sum()
        power_tiled = tiled_i.sum()

        print(f"Input power     : {power_input:.6f}")
        print(f"Original ASM    : {power_ref:.6f}")
        print(f"Tiled ASM       : {power_tiled:.6f}")

        print(f"ASM / Input     : {power_ref / power_input:.6f}")
        print(f"Tiled / Input   : {power_tiled / power_input:.6f}")
        print(f"Tiled / ASM     : {power_tiled / power_ref:.6f}")


        error_intensity = np.linalg.norm(tiled_i-ref_i) / max(np.linalg.norm(ref_i),1e-12)
        print(f"{label}: relative complex-field error={error_field:.6g}; intensity error={error_intensity:.6g}")
        np.save(OUTPUT_DIR/f"shifted_field_{label}.npy", tiled_np)
        np.save(OUTPUT_DIR/f"shifted_intensity_{label}.npy", tiled_i)
        np.save(OUTPUT_DIR/f"full_asm_field_{label}.npy",ref_np)
        fig,axs = plt.subplots(1,3,figsize=(12,4))
        axs[0].imshow(np.clip(ref_i,0,1),cmap="gray",vmin=0,vmax=1)
        axs[1].imshow(np.clip(tiled_i,0,1),cmap="gray",vmin=0,vmax=1)
        difference_image = axs[2].imshow(
            np.abs(ref_i - target_i),
            cmap="magma",
            vmin=INTENSITY_DIFFERENCE_VMIN,
            vmax=INTENSITY_DIFFERENCE_VMAX,
        )
        for ax,title in zip(axs,["Full-grid ASM","Tiled shifted ASM","Full ASM - Target"]):
            ax.set_title(title)
            ax.axis("off")
            # for t in range(TILE,N,TILE):
            #     ax.axvline(t-0.5,color="cyan",alpha=0.45,lw=0.6)
            #     ax.axhline(t-0.5,color="cyan",alpha=0.45,lw=0.6)
        fig.colorbar(
            difference_image,
            ax=axs[2],
            fraction=0.046,
            pad=0.04,
            label="Absolute intensity difference",
        )
        fig.suptitle(f"{label} z={z:.2f} m | Full ASM vs Target MSE {mse_full_target:.6g}")
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR/f"comparison_{label}.png",dpi=160)
        plt.close(fig)
    print(f"Saved to: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
