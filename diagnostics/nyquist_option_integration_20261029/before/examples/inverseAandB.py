import json
import sys
import math
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from optics.propagation import AngularSpectrum
from optics.experiment_utils import get_output_directory
from optics.image_metrics import (
    compute_image_metrics,
    compute_intensity_statistics,
    json_safe_number,
)
from optics.image_utils import (
    load_target_intensity,
    mean_squared_error,
    prepare_intensity_for_display,
)
from optics.phase_utils import save_phase_hologram, wrap_phase_in_place_


# -----------------------------------------------------------------------------
# 1. 計算条件
# -----------------------------------------------------------------------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

N = 256                 # まず重ければ 256 や 512 で試してから 1024 に上げてもよい
PITCH = 10e-6            # 1画素の大きさ [m]
WAVELENGTH = 633e-9      # 波長 [m], 赤
Z_A = 0.03                 # スクリーンまでの距離 [m]
Z_B = 0.05                 # スクリーンまでの距離 [m]

NUM_ITERS = 2000
LR = 0.05
AMPLITUDE = 1.0

TARGET_IMAGE_PATH_A = PROJECT_ROOT / "data" / "targets" / "pepper.tiff"
TARGET_IMAGE_PATH_B = PROJECT_ROOT / "data" / "targets" / "mandrill.tiff"
OUTPUT_DIR = get_output_directory(PROJECT_ROOT, __file__)

cfg = SimpleNamespace(nx=N, ny=N, lambdas=WAVELENGTH)


# -----------------------------------------------------------------------------
# 2. 目標強度を正規化せずに読み込む
# -----------------------------------------------------------------------------
target_intensity_A = load_target_intensity(
    TARGET_IMAGE_PATH_A, N, DEVICE, channel="red", normalization=None
)
target_intensity_B = load_target_intensity(
    TARGET_IMAGE_PATH_B, N, DEVICE, channel="red", normalization=None
)

# -----------------------------------------------------------------------------
# 3. 伝搬器を作る
# -----------------------------------------------------------------------------
propagation_A = AngularSpectrum(
    cfg=cfg,
    z=Z_A,
    pitch_x=PITCH,
    pitch_y=PITCH,
    pad_factor=2,
).to(DEVICE)

propagation_B = AngularSpectrum(
    cfg=cfg,
    z=Z_B,
    pitch_x=PITCH,
    pitch_y=PITCH,
    pad_factor=2,
).to(DEVICE)


# -----------------------------------------------------------------------------
# 4. 位相の最適化変数を作る
# -----------------------------------------------------------------------------
phi = torch.nn.Parameter(
    2 * torch.pi * torch.rand((N, N), dtype=torch.float32, device=DEVICE)
)

optimizer = torch.optim.Adam([phi], lr=LR)

loss_history = []


# -----------------------------------------------------------------------------
# 5. 振幅を固定して位相を最適化する
# -----------------------------------------------------------------------------
for step in range(NUM_ITERS):
    optimizer.zero_grad()

    field_at_slm = AMPLITUDE * torch.exp(1j * phi)

    # 順伝搬
    field_at_screen_A = propagation_A(field_at_slm)
    field_at_screen_B = propagation_B(field_at_slm)

    # スクリーン上の強度
    screen_intensity_A = torch.abs(field_at_screen_A) ** 2
    screen_intensity_B = torch.abs(field_at_screen_B) ** 2

    loss_A = mean_squared_error(target_intensity_A, screen_intensity_A)
    loss_B = mean_squared_error(target_intensity_B, screen_intensity_B)
    loss = loss_A + loss_B

    # 勾配計算
    loss.backward()

    # 位相だけを更新する。
    optimizer.step()
    wrap_phase_in_place_(phi)

    loss_history.append(loss.item())

    if step % 100 == 0 or step == NUM_ITERS - 1:
        print(
            f"step {step:4d}, "
            f"loss = {loss.item():.6f}, "
            f"loss_A = {loss_A.item():.6f}, "
            f"loss_B = {loss_B.item():.6f}"
        )


# -----------------------------------------------------------------------------
# 6. 同じ振幅で最終結果を計算する
# -----------------------------------------------------------------------------
with torch.no_grad():
    final_field_at_slm = AMPLITUDE * torch.exp(1j * phi)
    final_field_at_screen_A = propagation_A(final_field_at_slm)
    final_field_at_screen_B = propagation_B(final_field_at_slm)
    final_screen_intensity_A = torch.abs(final_field_at_screen_A) ** 2
    final_screen_intensity_B = torch.abs(final_field_at_screen_B) ** 2

    final_loss_A = mean_squared_error(
        target_intensity_A,
        final_screen_intensity_A,
    )
    final_loss_B = mean_squared_error(
        target_intensity_B,
        final_screen_intensity_B,
    )
    final_loss = final_loss_A + final_loss_B

print(f"final loss A = {final_loss_A.item():.6f}")
print(f"final loss B = {final_loss_B.item():.6f}")
print(f"final total loss = {final_loss.item():.6f}")


# -----------------------------------------------------------------------------
# 7. 保存用データを CPU に戻す
# -----------------------------------------------------------------------------
target_A_np = target_intensity_A.detach().cpu().numpy()
target_B_np = target_intensity_B.detach().cpu().numpy()
recon_A_np = final_screen_intensity_A.detach().cpu().numpy()
recon_B_np = final_screen_intensity_B.detach().cpu().numpy()
phase_np = phi.detach().cpu().numpy()

target_for_display_A = prepare_intensity_for_display(target_A_np, mode="clip")
target_for_display_B = prepare_intensity_for_display(target_B_np, mode="clip")
recon_for_display_A = prepare_intensity_for_display(recon_A_np, mode="clip")
recon_for_display_B = prepare_intensity_for_display(recon_B_np, mode="clip")


# -----------------------------------------------------------------------------
# 8. 位相ホログラムそのものを保存
# -----------------------------------------------------------------------------
phase_np = save_phase_hologram(
    phase_np,
    OUTPUT_DIR / "phase_hologram.npy",
    OUTPUT_DIR / "phase_hologram_preview.png",
)
np.save(OUTPUT_DIR / "reconstructed_A.npy", recon_A_np)
np.save(OUTPUT_DIR / "reconstructed_B.npy", recon_B_np)


# -----------------------------------------------------------------------------
# 9. 再生像の品質評価
# -----------------------------------------------------------------------------
print("\n=== Reconstruction Quality ===")
quality_results = {"data_range": 1.0, "planes": {}}

for target, recon, label, target_path in [
    (target_A_np, recon_A_np, "A", TARGET_IMAGE_PATH_A),
    (target_B_np, recon_B_np, "B", TARGET_IMAGE_PATH_B),
]:
    target_stats = compute_intensity_statistics(target)
    reconstructed_stats = compute_intensity_statistics(recon)
    metrics = compute_image_metrics(target, recon, data_range=1.0)
    psnr_text = "inf" if np.isinf(metrics["psnr"]) else f"{metrics['psnr']:.8g}"

    print(f"\n[Plane {label}]")
    print(
        "Target stats        : "
        f"min={target_stats['min']:.8g}, "
        f"max={target_stats['max']:.8g}, "
        f"mean={target_stats['mean']:.8g}"
    )
    print(
        "Reconstructed stats : "
        f"min={reconstructed_stats['min']:.8g}, "
        f"max={reconstructed_stats['max']:.8g}, "
        f"mean={reconstructed_stats['mean']:.8g}"
    )
    print(f"MSE  : {metrics['mse']:.8g}")
    print(f"PSNR : {psnr_text} dB")
    print(f"SSIM : {metrics['ssim']:.8g}")

    quality_results["planes"][label] = {
        "target_path": str(target_path),
        "reconstructed_path": str(
            OUTPUT_DIR / f"reconstructed_{label}.npy"
        ),
        "target_statistics": target_stats,
        "reconstructed_statistics": reconstructed_stats,
        "metrics": {
            name: json_safe_number(value)
            for name, value in metrics.items()
        },
    }

with (OUTPUT_DIR / "quality_metrics.json").open(
    "w", encoding="utf-8"
) as file:
    json.dump(
        quality_results,
        file,
        indent=2,
        ensure_ascii=False,
        allow_nan=False,
    )


# -----------------------------------------------------------------------------
# 10. 結果を可視化して保存
# -----------------------------------------------------------------------------
fig, axes = plt.subplots(1, 4, figsize=(12, 4))

axes[0].imshow(target_for_display_A, cmap="gray", vmin=0.0, vmax=1.0)
axes[0].set_title("Target intensity A")
axes[0].axis("off")

axes[1].imshow(recon_for_display_A, cmap="gray", vmin=0.0, vmax=1.0)
axes[1].set_title("Reconstructed intensity A")
axes[1].axis("off")

axes[2].imshow(target_for_display_B, cmap="gray", vmin=0.0, vmax=1.0)
axes[2].set_title("Target intensity B")
axes[2].axis("off")

axes[3].imshow(recon_for_display_B, cmap="gray", vmin=0.0, vmax=1.0)
axes[3].set_title("Reconstructed intensity B")
axes[3].axis("off")

fig.tight_layout()
fig.savefig(OUTPUT_DIR / "inverse_result.png", dpi=150)


# -----------------------------------------------------------------------------
# 11. 位相最適化中の損失を保存
# -----------------------------------------------------------------------------
fig2 = plt.figure(figsize=(5, 4))
plt.plot(loss_history)
plt.xlabel("iteration")
plt.ylabel("loss")
plt.yscale("log")
plt.title("Phase optimization loss")
plt.tight_layout()
fig2.savefig(OUTPUT_DIR / "loss_history.png", dpi=150)

plt.show()
