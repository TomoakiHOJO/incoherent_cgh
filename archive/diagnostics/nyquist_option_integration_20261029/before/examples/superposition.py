import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import matplotlib.pyplot as plt
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from optics.propagation import AngularSpectrum
from optics.experiment_utils import get_output_directory
from optics.image_utils import (
    load_target_intensity,
    mean_squared_error,
    prepare_intensity_for_display,
)
from optics.phase_utils import save_phase_hologram, wrap_phase_tensor


# -----------------------------------------------------------------------------
# 1. 計算条件
# -----------------------------------------------------------------------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

N = 256
PITCH = 10e-6
WAVELENGTH = 633e-9

Z_A = 0.10
Z_B = 0.15

TARGET_IMAGE_PATH_A = PROJECT_ROOT / "data" / "targets" / "target_A.png"
TARGET_IMAGE_PATH_B = PROJECT_ROOT / "data" / "targets" / "target_B.png"

OUTPUT_DIR = get_output_directory(PROJECT_ROOT, __file__)

cfg = SimpleNamespace(
    nx=N,
    ny=N,
    lambdas=WAVELENGTH,
)


# -----------------------------------------------------------------------------
# 2. 目標強度を共通関数で読み込む
# -----------------------------------------------------------------------------
target_intensity_A = load_target_intensity(
    TARGET_IMAGE_PATH_A, N, DEVICE, channel="red", normalization="mean"
)

target_intensity_B = load_target_intensity(
    TARGET_IMAGE_PATH_B, N, DEVICE, channel="red", normalization="mean"
)


# -----------------------------------------------------------------------------
# 3. 順伝播・逆伝播用の Angular Spectrum propagator
# -----------------------------------------------------------------------------
propagation_forward_A = AngularSpectrum(
    cfg=cfg,
    z=Z_A,
    pitch_x=PITCH,
    pitch_y=PITCH,
).to(DEVICE)

propagation_forward_B = AngularSpectrum(
    cfg=cfg,
    z=Z_B,
    pitch_x=PITCH,
    pitch_y=PITCH,
).to(DEVICE)

propagation_backward_A = AngularSpectrum(
    cfg=cfg,
    z=-Z_A,
    pitch_x=PITCH,
    pitch_y=PITCH,
).to(DEVICE)

propagation_backward_B = AngularSpectrum(
    cfg=cfg,
    z=-Z_B,
    pitch_x=PITCH,
    pitch_y=PITCH,
).to(DEVICE)


# -----------------------------------------------------------------------------
# 4. 各目標面の複素振幅を作る
# -----------------------------------------------------------------------------

# 目標強度 V から振幅 sqrt(V) を作る
target_amplitude_A = torch.sqrt(target_intensity_A)
target_amplitude_B = torch.sqrt(target_intensity_B)

# ランダム位相
random_phase_A = (
    2
    * torch.pi
    * torch.rand(
        (N, N),
        dtype=torch.float32,
        device=DEVICE,
    )
)

random_phase_B = (
    2
    * torch.pi
    * torch.rand(
        (N, N),
        dtype=torch.float32,
        device=DEVICE,
    )
)

# 各目標面の複素場
target_field_A = (
    target_amplitude_A
    * torch.exp(1j * random_phase_A)
)

target_field_B = (
    target_amplitude_B
    * torch.exp(1j * random_phase_B)
)


# -----------------------------------------------------------------------------
# 5. 各面から SLM 面へ逆伝播
# -----------------------------------------------------------------------------
field_from_A_at_slm = propagation_backward_A(
    target_field_A
)

field_from_B_at_slm = propagation_backward_B(
    target_field_B
)


# -----------------------------------------------------------------------------
# 6. 複素場を重ね合わせる
# -----------------------------------------------------------------------------
combined_field_at_slm = (
    field_from_A_at_slm
    +
    field_from_B_at_slm
)


# -----------------------------------------------------------------------------
# 7. phase-only SLM にする
# -----------------------------------------------------------------------------
phase_hologram = wrap_phase_tensor(torch.angle(combined_field_at_slm))

field_at_slm = torch.exp(
    1j * phase_hologram
)


# -----------------------------------------------------------------------------
# 8. 作ったホログラムを順伝播して確認
# -----------------------------------------------------------------------------
field_at_screen_A = propagation_forward_A(
    field_at_slm
)

field_at_screen_B = propagation_forward_B(
    field_at_slm
)

screen_intensity_A = torch.abs(
    field_at_screen_A
) ** 2

screen_intensity_B = torch.abs(
    field_at_screen_B
) ** 2

# -----------------------------------------------------------------------------
# 8.5. MSEを計算
# -----------------------------------------------------------------------------
mse_A = mean_squared_error(target_intensity_A, screen_intensity_A)
mse_B = mean_squared_error(target_intensity_B, screen_intensity_B)

total_mse = mse_A + mse_B

print(f"MSE A     = {mse_A.item():.6f}")
print(f"MSE B     = {mse_B.item():.6f}")
print(f"Total MSE = {total_mse.item():.6f}")

# -----------------------------------------------------------------------------
# 9. CPU に戻す
# -----------------------------------------------------------------------------
target_A_np = (
    target_intensity_A
    .detach()
    .cpu()
    .numpy()
)

target_B_np = (
    target_intensity_B
    .detach()
    .cpu()
    .numpy()
)

recon_A_np = (
    screen_intensity_A
    .detach()
    .cpu()
    .numpy()
)

recon_B_np = (
    screen_intensity_B
    .detach()
    .cpu()
    .numpy()
)

phase_np = (
    phase_hologram
    .detach()
    .cpu()
    .numpy()
)


# -----------------------------------------------------------------------------
# 10. 表示用に正規化
# -----------------------------------------------------------------------------
target_for_display_A = prepare_intensity_for_display(target_A_np, mode="max")
target_for_display_B = prepare_intensity_for_display(target_B_np, mode="max")
recon_for_display_A = prepare_intensity_for_display(recon_A_np, mode="max")
recon_for_display_B = prepare_intensity_for_display(recon_B_np, mode="max")


# -----------------------------------------------------------------------------
# 11. 位相ホログラムを保存
# -----------------------------------------------------------------------------
phase_np = save_phase_hologram(
    phase_np,
    OUTPUT_DIR / "superposition_phase_hologram.npy",
    OUTPUT_DIR / "superposition_phase_hologram_preview.png",
)


# -----------------------------------------------------------------------------
# 12. 結果表示
# -----------------------------------------------------------------------------
fig, axes = plt.subplots(
    1,
    4,
    figsize=(12, 4),
)

axes[0].imshow(
    target_for_display_A,
    cmap="Reds",
    vmin=0.0,
    vmax=1.0,
)
axes[0].set_title("Target intensity A")
axes[0].axis("off")

axes[1].imshow(
    target_for_display_B,
    cmap="Reds",
    vmin=0.0,
    vmax=1.0,
)
axes[1].set_title("Target intensity B")
axes[1].axis("off")

axes[2].imshow(
    recon_for_display_A,
    cmap="Reds",
    vmin=0.0,
    vmax=1.0,
)
axes[2].set_title("Superposition A")
axes[2].axis("off")

axes[3].imshow(
    recon_for_display_B,
    cmap="Reds",
    vmin=0.0,
    vmax=1.0,
)
axes[3].set_title("Superposition B")
axes[3].axis("off")

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "superposition_result.png",
    dpi=150,
)

plt.show()
