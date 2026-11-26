"""Export full 128x128 mask-overlap maps without any annotations."""
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Patch
import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from optics.spectral_diagnostics import shifted_tile_masks
from archive.utils.shifted_mask_figures import CMAP, COLORS, LEVELS, NORM

OUT = ROOT / "outputs/shifted_asm_mask_multiplicity_20261028"


def main():
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    panels = []
    count_arrays = []
    for label, weight in (("boundary_1", 1), ("boundary_half", .5)):
        counts = shifted_tile_masks(
            weight, field_size=256, tile_size=64, fft_size=128, pitch=1e-5,
            wavelength=633e-9, z=.03, output_tile=(1, 1),
        ).sum(0)
        assert counts.shape == (128, 128)
        assert counts[64, 64] == (9 if weight == 1 else 4)
        count_arrays.append(counts)
        rgb = np.zeros((128, 128, 3), dtype=np.uint8)
        for value in np.unique(counts):
            color = COLORS[int(value)].lstrip("#")
            rgb[counts == value] = [int(color[i:i+2], 16) for i in (0, 2, 4)]
        # Preserve origin='lower' used in the preceding scientific plots.
        rgb = np.flipud(rgb).copy()
        np.save(OUT / f"{label}_counts_128.npy", counts)
        native = Image.fromarray(rgb)
        path = OUT / f"{label}_clean_128.png"
        native.save(path)
        assert Image.open(path).size == (128, 128)
        enlarged = np.repeat(np.repeat(rgb, 8, axis=0), 8, axis=1)
        Image.fromarray(enlarged).save(OUT / f"{label}_clean_1024.png")
        panels.append(enlarged)
    # A blank gutter separates the two maps; no titles, axes, or marks.
    pair = np.concatenate([panels[0], np.full((1024, 32, 3), 255, np.uint8), panels[1]], axis=1)
    Image.fromarray(pair).save(OUT / "mask_overlap_clean_comparison.png")
    fig = plt.figure(figsize=(10.15625, 5))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(pair, interpolation="nearest")
    ax.set_axis_off()
    fig.savefig(OUT / "mask_overlap_clean_comparison.pdf", pad_inches=0, dpi=256)
    plt.close(fig)
    font = Path("/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc")
    font_manager.fontManager.addfont(str(font))
    plt.rcParams.update({
        "font.family": font_manager.FontProperties(fname=str(font)).get_name(),
        "font.size": 12, "axes.unicode_minus": False,
    })
    fig, axes = plt.subplots(1, 2, figsize=(11, 6.6), layout="constrained")
    for ax, counts, title in zip(axes, count_arrays, ("境界重み 1", "境界重み 1/2")):
        ax.imshow(counts, origin="lower", extent=(-64.5, 63.5, -64.5, 63.5),
                  cmap=CMAP, norm=NORM, interpolation="nearest", aspect="equal")
        ax.set_title(title)
        ax.set_xlabel("列方向のFFT周波数番号")
        ax.set_ylabel("行方向のFFT周波数番号")
        ax.set_xticks([-64, -32, 0, 32, 63])
        ax.set_yticks([-64, -32, 0, 32, 63])
    fig.legend(handles=[Patch(facecolor=COLORS[k], label=str(k)) for k in LEVELS],
               loc="outside lower center", ncol=6, frameon=False,
               title="マスク振幅重みの合計")
    for ext in ("png", "pdf", "svg"):
        fig.savefig(OUT / f"mask_overlap_128_axes_legend.{ext}", dpi=200,
                    bbox_inches="tight", pad_inches=.15)
    plt.close(fig)
    print(OUT / "mask_overlap_128_axes_legend.png")


if __name__ == "__main__":
    main()
