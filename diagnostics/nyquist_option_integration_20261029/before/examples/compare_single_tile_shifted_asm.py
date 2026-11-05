"""Compare shifted ASM with full-grid ASM for one fixed input tile."""

import sys
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from optics.experiment_utils import get_output_directory
from optics.propagation import AngularSpectrum
from optics.shifted_asm import shifted_asm_tile


N = 256
TILE = 64
PITCH = 10e-6
WAVELENGTH = 633e-9
DISTANCES = {"z003": 0.03, "z005": 0.05}
INPUT_TILE = (1, 1)
OUTPUT_TILES = ((0, 0), (1, 1), (1, 2), (2, 3))
AMPLITUDE = 1.008699
PAD_FACTOR = 2
BANDLIMIT = True
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DIFFERENCE_VMAX = {
    "z003": 0.3,
    "z005": 0.15,
}

DATA_DIR = PROJECT_ROOT / "data" / "propagation_slm"
OUTPUT_DIR = get_output_directory(PROJECT_ROOT, __file__)


def tile_slice(row, column):
    return (
        slice(row * TILE, (row + 1) * TILE),
        slice(column * TILE, (column + 1) * TILE),
    )


def relative_error(actual, reference):
    denominator = torch.linalg.vector_norm(reference).clamp_min(1e-12)
    return (torch.linalg.vector_norm(actual - reference) / denominator).item()


def main():
    phase_path = DATA_DIR / "phase_hologram.npy"
    if not phase_path.is_file():
        raise FileNotFoundError(f"Missing: {phase_path}")

    phase = np.load(phase_path, allow_pickle=False)
    if phase.shape != (N, N):
        raise ValueError(f"Expected phase {(N, N)}, got {phase.shape}")

    phase = torch.as_tensor(phase, dtype=torch.float32, device=DEVICE)
    field = (AMPLITUDE * torch.exp(1j * phase)).to(torch.complex64)

    input_slice = tile_slice(*INPUT_TILE)
    input_tile = field[input_slice]
    single_tile_field = torch.zeros_like(field)
    single_tile_field[input_slice] = input_tile

    cfg = SimpleNamespace(nx=N, ny=N, lambdas=WAVELENGTH)
    print(f"Input tile: {INPUT_TILE}, amplitude: {AMPLITUDE:.6f}")

    with torch.no_grad():
        for label, z in DISTANCES.items():
            ordinary_asm = AngularSpectrum(
                cfg,
                z,
                PITCH,
                PITCH,
                pad_factor=PAD_FACTOR,
            ).to(DEVICE)
            ordinary_field = ordinary_asm(single_tile_field)

            fig, axes = plt.subplots(
                len(OUTPUT_TILES),
                3,
                figsize=(12, 3.5 * len(OUTPUT_TILES)),
            )

            # 今回の距離に対応する差分画像の表示上限
            diff_vmax = DIFFERENCE_VMAX[label]

            print(f"\nz = {z:.2f} m")

            for row_index, output_tile in enumerate(OUTPUT_TILES):
                out_row, out_column = output_tile
                output_slice = tile_slice(out_row, out_column)
                ordinary_tile = ordinary_field[output_slice]

                shift_x = (out_row - INPUT_TILE[0]) * TILE * PITCH
                shift_y = (out_column - INPUT_TILE[1]) * TILE * PITCH

                shifted_tile = shifted_asm_tile(
                    input_tile,
                    wavelength=WAVELENGTH,
                    z=z,
                    pitch=PITCH,
                    shift_x=shift_x,
                    shift_y=shift_y,
                    pad_factor=PAD_FACTOR,
                    bandlimit=BANDLIMIT,
                )

                field_error = relative_error(shifted_tile, ordinary_tile)

                ordinary_intensity = ordinary_tile.abs().square()
                shifted_intensity = shifted_tile.abs().square()

                intensity_error = relative_error(
                    shifted_intensity, ordinary_intensity
                )

                print(
                    f"output tile {output_tile}: "
                    f"field error={field_error:.6g}, "
                    f"intensity error={intensity_error:.6g}"
                )

                name = f"{label}_out_{out_row}_{out_column}"

                np.save(
                    OUTPUT_DIR / f"ordinary_field_{name}.npy",
                    ordinary_tile.cpu().numpy(),
                )

                np.save(
                    OUTPUT_DIR / f"shifted_field_{name}.npy",
                    shifted_tile.cpu().numpy(),
                )

                ordinary_np = ordinary_intensity.cpu().numpy()
                shifted_np = shifted_intensity.cpu().numpy()
                difference_np = np.abs(shifted_np - ordinary_np)

                axes[row_index, 0].imshow(
                    ordinary_np, cmap="gray", vmin=0, vmax=1
                )

                axes[row_index, 1].imshow(
                    shifted_np, cmap="gray", vmin=0, vmax=1
                )

                # 差分画像 : 同じ距離の全タイルで共通スケール
                im_diff = axes[row_index, 2].imshow(
                    difference_np,
                    cmap="magma",
                    vmin=0,
                    vmax=diff_vmax,
                )

                axes[row_index, 0].set_title(
                    f"Ordinary ASM\noutput {output_tile}"
                )
                axes[row_index, 1].set_title("Shifted ASM")
                axes[row_index, 2].set_title(
                    f"Abs. difference\nrelative error={intensity_error:.3g}"
                )

            for ax in axes.flat:
                ax.axis("off")

            fig.suptitle(
                f"Input tile {INPUT_TILE}, z={z:.2f} m, pad factor={PAD_FACTOR}"
            )

            # カラーバー用の余白を確保
            fig.tight_layout(rect=(0, 0, 0.90, 0.98))

            # 3列目の全タイルで共通のカラーバー
            cax = fig.add_axes([0.92, 0.12, 0.018, 0.76])

            cbar = fig.colorbar(im_diff, cax=cax)
            cbar.set_label("Absolute intensity difference")

            fig.savefig(
                OUTPUT_DIR / f"comparison_{label}.png",
                dpi=160,
            )
            plt.close(fig)

    print(f"\nSaved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
