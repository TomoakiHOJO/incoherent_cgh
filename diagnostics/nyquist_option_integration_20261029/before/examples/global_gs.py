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

NUM_ITERS = 200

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

target_amplitude_A = torch.sqrt(target_intensity_A)
target_amplitude_B = torch.sqrt(target_intensity_B)


# -----------------------------------------------------------------------------
# 3. 伝播器
# -----------------------------------------------------------------------------
prop_forward_A = AngularSpectrum(
    cfg=cfg,
    z=Z_A,
    pitch_x=PITCH,
    pitch_y=PITCH,
).to(DEVICE)

prop_forward_B = AngularSpectrum(
    cfg=cfg,
    z=Z_B,
    pitch_x=PITCH,
    pitch_y=PITCH,
).to(DEVICE)

prop_backward_A = AngularSpectrum(
    cfg=cfg,
    z=-Z_A,
    pitch_x=PITCH,
    pitch_y=PITCH,
).to(DEVICE)

prop_backward_B = AngularSpectrum(
    cfg=cfg,
    z=-Z_B,
    pitch_x=PITCH,
    pitch_y=PITCH,
).to(DEVICE)


# -----------------------------------------------------------------------------
# 4. 初期位相
# -----------------------------------------------------------------------------
phi = (
    2
    * torch.pi
    * torch.rand(
        (N, N),
        dtype=torch.float32,
        device=DEVICE,
    )
)

field_at_slm = torch.exp(1j * phi)

loss_history = []


# -----------------------------------------------------------------------------
# 5. Global GS
# -----------------------------------------------------------------------------
for step in range(NUM_ITERS):

    # -------------------------------------------------------------------------
    # 現在のSLM場をA/Bへ同時に伝播
    # -------------------------------------------------------------------------
    field_A = prop_forward_A(field_at_slm)
    field_B = prop_forward_B(field_at_slm)

    # -------------------------------------------------------------------------
    # 各面で目標振幅を強制
    # -------------------------------------------------------------------------
    constrained_A = (
        target_amplitude_A
        * torch.exp(1j * torch.angle(field_A))
    )

    constrained_B = (
        target_amplitude_B
        * torch.exp(1j * torch.angle(field_B))
    )

    # -------------------------------------------------------------------------
    # それぞれSLMへ逆伝播
    # -------------------------------------------------------------------------
    field_back_A = prop_backward_A(constrained_A)
    field_back_B = prop_backward_B(constrained_B)

    # -------------------------------------------------------------------------
    # SLM面で平均
    # -------------------------------------------------------------------------
    combined_field = (
        field_back_A
        +
        field_back_B
    ) / 2.0

    # -------------------------------------------------------------------------
    # phase-only SLM制約
    # -------------------------------------------------------------------------
    phi = wrap_phase_tensor(torch.angle(combined_field))
    field_at_slm = torch.exp(1j * phi)

    # -------------------------------------------------------------------------
    # 評価
    # -------------------------------------------------------------------------
    with torch.no_grad():

        eval_A = prop_forward_A(field_at_slm)
        eval_B = prop_forward_B(field_at_slm)

        intensity_A = torch.abs(eval_A) ** 2
        intensity_B = torch.abs(eval_B) ** 2

        mse_A = mean_squared_error(target_intensity_A, intensity_A)
        mse_B = mean_squared_error(target_intensity_B, intensity_B)

        total_mse = mse_A + mse_B

        loss_history.append(total_mse.item())

    if step % 20 == 0:
        print(
            f"step {step:4d}, "
            f"MSE A = {mse_A.item():.6f}, "
            f"MSE B = {mse_B.item():.6f}, "
            f"total = {total_mse.item():.6f}"
        )


# -----------------------------------------------------------------------------
# 6. 最終結果
# -----------------------------------------------------------------------------
with torch.no_grad():

    final_field_A = prop_forward_A(field_at_slm)
    final_field_B = prop_forward_B(field_at_slm)

    final_intensity_A = torch.abs(final_field_A) ** 2
    final_intensity_B = torch.abs(final_field_B) ** 2

    final_mse_A = mean_squared_error(target_intensity_A, final_intensity_A)
    final_mse_B = mean_squared_error(target_intensity_B, final_intensity_B)

print(f"Final MSE A     = {final_mse_A.item():.6f}")
print(f"Final MSE B     = {final_mse_B.item():.6f}")
print(
    f"Final Total MSE = "
    f"{(final_mse_A + final_mse_B).item():.6f}"
)


# -----------------------------------------------------------------------------
# 7. CPUへ
# -----------------------------------------------------------------------------
target_A_np = target_intensity_A.cpu().numpy()
target_B_np = target_intensity_B.cpu().numpy()

recon_A_np = final_intensity_A.cpu().numpy()
recon_B_np = final_intensity_B.cpu().numpy()

phase_np = torch.angle(field_at_slm).cpu().numpy()


# -----------------------------------------------------------------------------
# 8. 表示用正規化
# -----------------------------------------------------------------------------
target_display_A = prepare_intensity_for_display(target_A_np, mode="max")
target_display_B = prepare_intensity_for_display(target_B_np, mode="max")
recon_display_A = prepare_intensity_for_display(recon_A_np, mode="max")
recon_display_B = prepare_intensity_for_display(recon_B_np, mode="max")


# -----------------------------------------------------------------------------
# 9. 位相保存
# -----------------------------------------------------------------------------
phase_np = save_phase_hologram(
    phase_np,
    OUTPUT_DIR / "global_gs_phase.npy",
    OUTPUT_DIR / "global_gs_phase_preview.png"
)


# -----------------------------------------------------------------------------
# 10. 結果表示
# -----------------------------------------------------------------------------
fig, axes = plt.subplots(1, 4, figsize=(12, 4))

axes[0].imshow(target_display_A, cmap="Reds")
axes[0].set_title("Target A")
axes[0].axis("off")

axes[1].imshow(target_display_B, cmap="Reds")
axes[1].set_title("Target B")
axes[1].axis("off")

axes[2].imshow(recon_display_A, cmap="Reds")
axes[2].set_title("Global GS A")
axes[2].axis("off")

axes[3].imshow(recon_display_B, cmap="Reds")
axes[3].set_title("Global GS B")
axes[3].axis("off")

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "global_gs_result.png",
    dpi=150,
)


fig2 = plt.figure(figsize=(5, 4))

plt.plot(loss_history)
plt.xlabel("iteration")
plt.ylabel("MSE A + MSE B")
plt.tight_layout()

fig2.savefig(
    OUTPUT_DIR / "global_gs_loss.png",
    dpi=150,
)

plt.show()
