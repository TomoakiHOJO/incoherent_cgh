import sys
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import torch


# -----------------------------------------------------------------------------
# optics を読み込めるようにする
# -----------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from optics.propagation import AngularSpectrum
from optics.experiment_utils import get_output_directory
from optics.image_utils import (
    load_target_intensity,
    mean_squared_error,
    prepare_intensity_for_display,
)
from optics.phase_utils import plot_phase, wrap_phase_tensor


# -----------------------------------------------------------------------------
# 1. 計算条件
# -----------------------------------------------------------------------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

N = 1024
PITCH = 10e-6
WAVELENGTH = 633e-9
Z = 0.10

TARGET_IMAGE_PATH = (
    PROJECT_ROOT
    / "data"
    / "targets"
    / "target_A.png"
)

OUTPUT_DIR = get_output_directory(PROJECT_ROOT, __file__)

cfg = SimpleNamespace(
    nx=N,
    ny=N,
    lambdas=WAVELENGTH,
)


# -----------------------------------------------------------------------------
# 2. 目標強度画像を共通関数で読み込む
# -----------------------------------------------------------------------------
target_intensity = load_target_intensity(
    TARGET_IMAGE_PATH,
    N,
    DEVICE,
    channel="red",
    normalization=None,
)


# -----------------------------------------------------------------------------
# 3. 目標面の複素振幅を決める
# -----------------------------------------------------------------------------
# 強度 I = |U|^2 なので,
# 振幅は sqrt(I).
#
# 今回は目標面の位相をすべて 0 と仮定する.
target_field = torch.sqrt(
    target_intensity
).to(torch.complex64)


# -----------------------------------------------------------------------------
# 4. 逆伝播器を作る
# -----------------------------------------------------------------------------
backward_propagation = AngularSpectrum(
    cfg=cfg,
    z=-Z,
    pitch_x=PITCH,
    pitch_y=PITCH,
).to(DEVICE)


# -----------------------------------------------------------------------------
# 5. 目標面から入力面へ逆伝播
# -----------------------------------------------------------------------------
field_at_input = backward_propagation(
    target_field
)


# -----------------------------------------------------------------------------
# 6. 入力面の振幅と位相を見る
# -----------------------------------------------------------------------------
input_amplitude = torch.abs(
    field_at_input
)

input_phase = wrap_phase_tensor(torch.angle(field_at_input))


# -----------------------------------------------------------------------------
# 7. 本当に戻るか順伝播して確認
# -----------------------------------------------------------------------------
forward_propagation = AngularSpectrum(
    cfg=cfg,
    z=Z,
    pitch_x=PITCH,
    pitch_y=PITCH,
).to(DEVICE)

reconstructed_field = forward_propagation(
    field_at_input
)

reconstructed_intensity = (
    torch.abs(reconstructed_field) ** 2
)


# -----------------------------------------------------------------------------
# 8. 誤差を確認
# -----------------------------------------------------------------------------
mse = mean_squared_error(target_intensity, reconstructed_intensity)

print(
    "MSE:",
    mse.item(),
)


# -----------------------------------------------------------------------------
# 9. CPU に戻す
# -----------------------------------------------------------------------------
target_np = (
    target_intensity
    .detach()
    .cpu()
    .numpy()
)

recon_np = (
    reconstructed_intensity
    .detach()
    .cpu()
    .numpy()
)

amplitude_np = (
    input_amplitude
    .detach()
    .cpu()
    .numpy()
)

phase_np = (
    input_phase
    .detach()
    .cpu()
    .numpy()
)

target_display = prepare_intensity_for_display(target_np, mode="max")
recon_display = prepare_intensity_for_display(recon_np, mode="max")
amplitude_display = prepare_intensity_for_display(amplitude_np, mode="max")


# -----------------------------------------------------------------------------
# 10. 可視化
# -----------------------------------------------------------------------------
fig, axes = plt.subplots(
    1,
    4,
    figsize=(16, 4),
)

axes[0].imshow(
    target_display,
    cmap="Reds",
    vmin=0.0,
    vmax=1.0,
)
axes[0].set_title(
    "Target intensity"
)
axes[0].axis("off")

axes[1].imshow(
    recon_display,
    cmap="Reds",
    vmin=0.0,
    vmax=1.0,
)
axes[1].set_title(
    "Reconstructed intensity"
)
axes[1].axis("off")

axes[2].imshow(
    amplitude_display,
    cmap="gray",
    vmin=0.0,
    vmax=1.0,
)
axes[2].set_title(
    "Input amplitude"
)
axes[2].axis("off")

plot_phase(axes[3], phase_np, title="Input phase")
axes[3].axis("off")

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR
    / "inverse_by_backpropagation.png",
    dpi=150,
)

plt.show()
