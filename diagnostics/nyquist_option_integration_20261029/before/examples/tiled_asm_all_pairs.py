"""16入力タイル -> 16出力タイルの全組合せをASMで伝播・複素加算する検証コード。

配置: examples/tiled_asm_all_pairs.py
実行: python examples/tiled_asm_all_pairs.py

注意: 現段階では各入力タイルを256x256のゼロ埋め波面にして従来ASMで伝播する。
64x64 FFTやShifted ASMではない。全領域ASMとの線形性検証が目的。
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
from optics.image_utils import prepare_intensity_for_display
from optics.propagation import AngularSpectrum

# inverseAandBsinpuku.py と同じ条件
N = 256
TILE = 64
PITCH = 10e-6
WAVELENGTH = 633e-9
DISTANCES = {"pepper": 0.03, "mandrill": 0.05}
AMPLITUDE = 1.008699
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DATA_DIR = PROJECT_ROOT / "data" / "propagation_slm"
OUTPUT_DIR = get_output_directory(PROJECT_ROOT, __file__)


def tile_slices(n: int = N, tile: int = TILE):
    if n % tile:
        raise ValueError("N must be divisible by TILE")
    return [
        (slice(i, i + tile), slice(j, j + tile))
        for i in range(0, n, tile)
        for j in range(0, n, tile)
    ]


def main():
    phase_path = DATA_DIR / "phase_hologram.npy"
    if not phase_path.is_file():
        raise FileNotFoundError(
            f"{phase_path} が見つかりません."
        )

    phase = np.load(phase_path)
    if phase.shape != (N, N):
        raise ValueError(f"位相は {(N, N)} のはずですが {phase.shape} です")

    phase_tensor = torch.as_tensor(phase, dtype=torch.float32, device=DEVICE)
    field_slm = (AMPLITUDE * torch.exp(1j * phase_tensor)).to(torch.complex64)
    print(f"SLM amplitude: {AMPLITUDE:.6f}")
    tiles = tile_slices()
    cfg = SimpleNamespace(nx=N, ny=N, lambdas=WAVELENGTH)

    with torch.no_grad():
        for label, z in DISTANCES.items():
            propagator = AngularSpectrum(cfg, z, PITCH, PITCH).to(DEVICE)
            reference = propagator(field_slm)  # 全入力を一括伝播
            # 各出力タイルごとに16入力タイルからの寄与を累積
            output_tiles = [
                torch.zeros((TILE, TILE), device=DEVICE, dtype=field_slm.dtype)
                for _ in tiles
            ]
            for input_id, input_slice in enumerate(tiles):
                input_field = torch.zeros_like(field_slm)
                input_field[input_slice] = field_slm[input_slice]
                propagated = propagator(input_field)
                for output_id, output_slice in enumerate(tiles):
                    output_tiles[output_id] += propagated[output_slice]
                print(f"z={z:.2f} m ({label}): 入力タイル {input_id + 1}/{len(tiles)} 完了")

            tiled = torch.empty_like(reference)
            for output_slice, output_field in zip(tiles, output_tiles):
                tiled[output_slice] = output_field

            denom = torch.linalg.vector_norm(reference).clamp_min(1e-12)
            field_error = (torch.linalg.vector_norm(tiled - reference) / denom).item()
            intensity_reference = reference.abs().square().cpu().numpy()
            intensity_tiled = tiled.abs().square().cpu().numpy()
            intensity_error = (
                np.linalg.norm(intensity_tiled - intensity_reference)
                / max(np.linalg.norm(intensity_reference), 1e-12)
            )
            print(f"{label}: complex relative L2 error = {field_error:.3e}")
            print(f"{label}: intensity relative L2 error = {intensity_error:.3e}")

            np.save(OUTPUT_DIR / f"tiled_field_{label}.npy", tiled.cpu().numpy())
            np.save(OUTPUT_DIR / f"tiled_intensity_{label}.npy", intensity_tiled)
            np.save(OUTPUT_DIR / f"reference_intensity_{label}.npy", intensity_reference)

            fig, axes = plt.subplots(1, 3, figsize=(12, 4))
            for ax, image, title in zip(
                axes,
                [intensity_reference, intensity_tiled, np.abs(intensity_tiled - intensity_reference)],
                ["Full ASM", "16 x 16 tile sum", "Absolute intensity difference"],
            ):
                if title.startswith("Absolute"):
                    ax.imshow(image, cmap="magma")
                else:
                    # 同じスケールで比較するためreferenceの最大値を両者に共通使用
                    ax.imshow(np.clip(image, 0, 1), cmap="gray", vmin=0, vmax=1)
                ax.set_title(title)
                ax.axis("off")
                # 64x64タイルの境界線
                for k in range(TILE, N, TILE):
                    ax.axhline(k - 0.5, color="cyan", alpha=0.4, linewidth=0.5)
                    ax.axvline(k - 0.5, color="cyan", alpha=0.4, linewidth=0.5)
            fig.suptitle(f"Plane {label}, z={z:.2f} m | field error={field_error:.2e}")
            fig.tight_layout()
            fig.savefig(OUTPUT_DIR / f"tile_comparison_{label}.png", dpi=160)
            plt.close(fig)

    print(f"保存先: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
