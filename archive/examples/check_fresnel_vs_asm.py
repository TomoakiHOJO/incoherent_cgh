import sys
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import torch


# examples フォルダから直接実行しても optics を読み込めるようにする。
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from archive.optics.fresnel_propagation import FresnelPropagation
from optics.experiment_utils import get_output_directory
from optics.image_utils import mean_squared_error, prepare_intensity_for_display
from optics.propagation import AngularSpectrum


# -----------------------------------------------------------------------------
# 1. 基本設定
# -----------------------------------------------------------------------------

OUTPUT_DIR = get_output_directory(PROJECT_ROOT, __file__)

N = 512

WAVELENGTH = 633e-9   # [m]
PITCH = 10e-6         # [m]
Z = 0.0809              # [m]

# 円形開口の半径
RADIUS = 0.5e-3       # [m]

cfg = SimpleNamespace(
    nx=N,
    ny=N,
    lambdas=WAVELENGTH,
)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print(f"device = {device}")


# -----------------------------------------------------------------------------
# 2. 入力面の座標
# -----------------------------------------------------------------------------

x = (
    torch.arange(N, dtype=torch.float32)
    - N // 2
) * PITCH

y = (
    torch.arange(N, dtype=torch.float32)
    - N // 2
) * PITCH

X, Y = torch.meshgrid(
    x,
    y,
    indexing="ij",
)


# -----------------------------------------------------------------------------
# 3. 入力場
# -----------------------------------------------------------------------------
#
# 振幅1の円形開口を使う。
#
#       U0(x, y) = 1   inside aperture
#                = 0   outside aperture
#
# 位相は全点で0。
# -----------------------------------------------------------------------------

aperture = (
    X**2 + Y**2 <= RADIUS**2
).to(torch.float32)

field0 = aperture.to(
    dtype=torch.complex64,
    device=device,
)


# -----------------------------------------------------------------------------
# 4. Angular Spectrum Method
# -----------------------------------------------------------------------------

asm = AngularSpectrum(
    cfg=cfg,
    z=Z,
    pitch_x=PITCH,
    pitch_y=PITCH,
).to(device)

field_asm = asm(field0)

intensity_asm = (
    torch.abs(field_asm) ** 2
)


# -----------------------------------------------------------------------------
# 5. Convolution Fresnel
# -----------------------------------------------------------------------------

fresnel = FresnelPropagation(
    cfg=cfg,
    z=Z,
    pitch_x=PITCH,
    pitch_y=PITCH,
).to(device)

field_fresnel = fresnel(field0)

intensity_fresnel = (
    torch.abs(field_fresnel) ** 2
)


# -----------------------------------------------------------------------------
# 6. 最大値で正規化
# -----------------------------------------------------------------------------
#
# 今回は「回折パターンの形」を比較したいので、
# それぞれ最大値を1にする。
# -----------------------------------------------------------------------------

intensity_asm_norm = (
    intensity_asm
    / intensity_asm.max()
)

intensity_fresnel_norm = (
    intensity_fresnel
    / intensity_fresnel.max()
)


# -----------------------------------------------------------------------------
# 7. 差分
# -----------------------------------------------------------------------------

difference = torch.abs(
    intensity_asm_norm
    - intensity_fresnel_norm
)

mean_absolute_error = torch.mean(difference)

mse = mean_squared_error(
    intensity_asm_norm,
    intensity_fresnel_norm,
)

max_error = difference.max()
rmse = torch.sqrt(mse)

print()
print("Comparison")
print(f"  wavelength = {WAVELENGTH * 1e9:.1f} nm")
print(f"  pitch      = {PITCH * 1e6:.1f} um")
print(f"  z          = {Z:.3f} m")
print(f"  radius     = {RADIUS * 1e3:.3f} mm")
print()
print("  Error relative to peak-normalized intensity")
print(f"  MAE        = {mean_absolute_error.item():.6e} "
      f"({100 * mean_absolute_error.item():.4f} %)")
print(f"  RMSE       = {rmse.item():.6e} "
      f"({100 * rmse.item():.4f} %)")
print(f"  MSE        = {mse.item():.6e}")
print(f"  max error  = {max_error.item():.6e} "
      f"({100 * max_error.item():.4f} %)")


# -----------------------------------------------------------------------------
# 8. CPU に移す
# -----------------------------------------------------------------------------

input_cpu = prepare_intensity_for_display(torch.abs(field0), mode="clip")
asm_cpu = prepare_intensity_for_display(intensity_asm, mode="max")
fresnel_cpu = prepare_intensity_for_display(intensity_fresnel, mode="max")

difference_percent_cpu = (
    100.0 * difference
    .detach()
    .cpu()
    .numpy()
)


# -----------------------------------------------------------------------------
# 9. 表示範囲
# -----------------------------------------------------------------------------

coordinate_mm = x.numpy() * 1e3

extent = [
    coordinate_mm[0],
    coordinate_mm[-1],
    coordinate_mm[0],
    coordinate_mm[-1],
]


# -----------------------------------------------------------------------------
# 10. 2次元強度分布を比較
# -----------------------------------------------------------------------------

fig, axes = plt.subplots(
    1,
    4,
    figsize=(18, 4.5),
    constrained_layout=True,
)

input_image = axes[0].imshow(
    input_cpu,
    extent=extent,
    origin="lower",
    cmap="gray",
    vmin=0.0,
    vmax=1.0,
)

axes[0].set_title("Input aperture")
fig.colorbar(
    input_image,
    ax=axes[0],
    label="Amplitude",
    shrink=0.82,
)


asm_image = axes[1].imshow(
    asm_cpu,
    extent=extent,
    origin="lower",
    cmap="inferno",
    vmin=0.0,
    vmax=1.0,
)

axes[1].set_title("Angular Spectrum")


axes[2].imshow(
    fresnel_cpu,
    extent=extent,
    origin="lower",
    cmap="inferno",
    vmin=0.0,
    vmax=1.0,
)

axes[2].set_title("Fresnel")

# ASM と Fresnel は同じ 0〜1 の強度スケールを使う。
fig.colorbar(
    asm_image,
    ax=[axes[1], axes[2]],
    label="Peak-normalized intensity",
    shrink=0.82,
)


difference_image = axes[3].imshow(
    difference_percent_cpu,
    extent=extent,
    origin="lower",
    cmap="viridis",
    vmin=0.0,
    vmax=max(100 * max_error.item(), 1e-8),
)

axes[3].set_title("Absolute difference")
fig.colorbar(
    difference_image,
    ax=axes[3],
    label="Difference [% of peak]",
    shrink=0.82,
)


for ax in axes:
    ax.set_xlabel("x [mm]")
    ax.set_ylabel("y [mm]")


fig.suptitle(
    "ASM vs. Fresnel (each intensity is independently peak-normalized)\n"
    f"MAE={100 * mean_absolute_error.item():.4f} %, "
    f"RMSE={100 * rmse.item():.4f} %, "
    f"max={100 * max_error.item():.4f} %"
)


output_path = (
    OUTPUT_DIR / "fresnel_vs_asm.png"
)

output_path.parent.mkdir(
    exist_ok=True
)

fig.savefig(
    output_path,
    dpi=200,
)

print()
print(f"saved: {output_path}")


# -----------------------------------------------------------------------------
# 11. 中央断面を比較
# -----------------------------------------------------------------------------
#
# y = 0 の断面を取り出す。
# 2次元画像だけより細かな違いが見やすい。
# -----------------------------------------------------------------------------

center = N // 2

asm_line = asm_cpu[:, center]
fresnel_line = fresnel_cpu[:, center]

fig_line, ax = plt.subplots(
    figsize=(8, 4)
)

ax.plot(
    coordinate_mm,
    asm_line,
    label="Angular Spectrum",
)

ax.plot(
    coordinate_mm,
    fresnel_line,
    label="Fresnel",
    linestyle="--",
)

ax.set_xlabel("x [mm]")
ax.set_ylabel("Normalized intensity")
ax.set_title("Center cross section")
ax.legend()
ax.grid()

fig_line.tight_layout()


line_output_path = (
    OUTPUT_DIR / "fresnel_vs_asm_cross_section.png"
)

fig_line.savefig(
    line_output_path,
    dpi=200,
)

print(f"saved: {line_output_path}")


plt.show()
