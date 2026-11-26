"""Show all 4x4 input-tile masks and their sum for output tile (1,1)."""
from pathlib import Path
import hashlib
import json
import sys

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from archive.utils.shifted_mask_figures import MODES

PREVIOUS_OUT = ROOT / "outputs/shifted_asm_mask_multiplicity_20261028/soft_mask_comparison"

OUT = PREVIOUS_OUT / "per_input_masks_and_sum"


def build_figure(masks, total, title):
    fig = plt.figure(figsize=(15, 9.5), layout="constrained")
    left, right = fig.subfigures(1, 2, width_ratios=[1.65, 1], wspace=.045)
    axes = left.subplots(4, 4, sharex=True, sharey=True)
    for r in range(4):
        for c in range(4):
            ax = axes[r, c]
            im = ax.imshow(masks[r*4+c], origin="lower", interpolation="nearest",
                           extent=(-64.5, 63.5, -64.5, 63.5), cmap="viridis", vmin=0, vmax=1)
            ax.set_title(f"入力 ({r},{c})", fontsize=11, pad=4)
            ax.set_xticks([-64, 0, 63]); ax.set_yticks([-64, 0, 63])
            ax.tick_params(labelsize=9)
    left.suptitle("各入力タイルからのマスク（4×4枚）", fontsize=15)
    left.supxlabel("列方向のFFT周波数番号", fontsize=12)
    left.supylabel("行方向のFFT周波数番号", fontsize=12)
    cb = left.colorbar(im, ax=axes, orientation="horizontal", shrink=.8,
                       fraction=.045, pad=.025, aspect=42)
    cb.set_label("各マスクの振幅重み", fontsize=12)
    cb.set_ticks([0, .25, .5, .75, 1])

    ax = right.subplots()
    im = ax.imshow(total, origin="lower", interpolation="nearest",
                   extent=(-64.5, 63.5, -64.5, 63.5), cmap="viridis", vmin=0, vmax=9)
    ax.set_title("16枚を同じ周波数位置で足した結果", fontsize=14, pad=14)
    ax.set_xticks([-64, -32, 0, 32, 63]); ax.set_yticks([-64, -32, 0, 32, 63])
    ax.set_xlabel("列方向のFFT周波数番号", fontsize=12)
    ax.set_ylabel("行方向のFFT周波数番号", fontsize=12)
    cb = right.colorbar(im, ax=ax, orientation="horizontal", shrink=.95,
                        fraction=.045, pad=.075, aspect=32)
    cb.set_label("マスク振幅重みの合計", fontsize=12)
    cb.set_ticks([0, 1, 2, 3, 4, 6, 9])
    fig.suptitle(f"出力タイル (1,1) に対する周波数マスク  ｜  {title}\n"
                 "各パネルはゼロパディング込み128×128のFFT格子全体", fontsize=17)
    return fig


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    font = Path("/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc")
    font_manager.fontManager.addfont(str(font))
    plt.rcParams.update({"font.family": font_manager.FontProperties(fname=str(font)).get_name(),
                         "font.size": 11, "axes.unicode_minus": False})
    source = PREVIOUS_OUT/"mask_arrays.npz"
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    data = np.load(source)
    checks = {}
    with PdfPages(OUT/"all_three_mask_modes.pdf") as pdf:
        for name, _, _, title in MODES:
            masks, total = data[f"{name}_masks"], data[f"{name}_total"]
            assert masks.shape == (16, 128, 128) and total.shape == (128, 128)
            np.testing.assert_array_equal(masks.sum(axis=0), total)
            fig = build_figure(masks, total, title)
            for ext in ("png", "pdf", "svg"):
                fig.savefig(OUT/f"{name}_16_masks_and_sum.{ext}", dpi=200,
                            bbox_inches="tight", pad_inches=.15)
            pdf.savefig(fig, bbox_inches="tight", pad_inches=.15)
            plt.close(fig)
            checks[name] = dict(sum_max_absolute_error=float(np.abs(masks.sum(0)-total).max()),
                                dc_sum=float(total[64, 64]))
    assert hashlib.sha256(source.read_bytes()).hexdigest() == source_hash
    (OUT/"provenance.json").write_text(json.dumps(dict(source=str(source), source_sha256=source_hash,
        order="row-major input tiles (0,0)..(3,3), row 0 at top of the 4x4 panel layout",
        individual_mask_color_scale=[0, 1], sum_color_scale=[0, 9],
        display="full 128x128 FFT grid, fftshift, origin lower; no display-only boundary overlays",
        checks=checks), indent=2, ensure_ascii=False))
    print(json.dumps(checks, indent=2))
    print(OUT)


if __name__ == "__main__":
    main()
