import json
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from optics.shifted_asm import TiledShiftedAngularSpectrum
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
from optics.phase_utils import save_phase_hologram


# -----------------------------------------------------------------------------
# 1. 計算条件
# -----------------------------------------------------------------------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

N = 256
TILE_SIZE = 64
PITCH = 10e-6
WAVELENGTH = 633e-9
Z_A = 0.03
Z_B = 0.05

PAD_FACTOR = 2
BANDLIMIT = True
MASK_TYPE = "hard"  # "hard", "soft", or "inward"
BOUNDARY_WEIGHT = 0.5  # hard only: 0, 0.5, or 1
MASK_DELTA_PIXELS = 16.0  # soft/inward half width in gradient/pitch units
NYQUIST_AVERAGE = False  # opt in to averaging +/- Nyquist endpoints

NUM_ITERS = 2000
LR = 0.05

TARGET_IMAGE_PATH_A = PROJECT_ROOT / "data" / "targets" / "pepper.tiff"
TARGET_IMAGE_PATH_B = PROJECT_ROOT / "data" / "targets" / "mandrill.tiff"

OUTPUT_DIR = get_output_directory(PROJECT_ROOT, __file__)


# -----------------------------------------------------------------------------
# 2. 目標強度を読み込む（平均強度の正規化はしない）
# -----------------------------------------------------------------------------
target_intensity_A = load_target_intensity(
    TARGET_IMAGE_PATH_A, N, DEVICE, channel="red", normalization=None
)
target_intensity_B = load_target_intensity(
    TARGET_IMAGE_PATH_B, N, DEVICE, channel="red", normalization=None
)
print(f"target_intensity_A: mean={target_intensity_A.mean():.6f}")
print(f"target_intensity_B: mean={target_intensity_B.mean():.6f}")



# -----------------------------------------------------------------------------
# 3. タイル化Shifted ASMによる2平面伝搬
# -----------------------------------------------------------------------------
propagation_A = TiledShiftedAngularSpectrum(
    field_size=N,
    tile_size=TILE_SIZE,
    wavelength=WAVELENGTH,
    z=Z_A,
    pitch=PITCH,
    pad_factor=PAD_FACTOR,
    bandlimit=BANDLIMIT,
    mask_type=MASK_TYPE,
    boundary_weight=BOUNDARY_WEIGHT,
    mask_delta_pixels=MASK_DELTA_PIXELS,
    nyquist_average=NYQUIST_AVERAGE,
).to(DEVICE)

propagation_B = TiledShiftedAngularSpectrum(
    field_size=N,
    tile_size=TILE_SIZE,
    wavelength=WAVELENGTH,
    z=Z_B,
    pitch=PITCH,
    pad_factor=PAD_FACTOR,
    bandlimit=BANDLIMIT,
    mask_type=MASK_TYPE,
    boundary_weight=BOUNDARY_WEIGHT,
    mask_delta_pixels=MASK_DELTA_PIXELS,
    nyquist_average=NYQUIST_AVERAGE,
).to(DEVICE)


# -----------------------------------------------------------------------------
# 4. 最適化変数：位相 + 全画素共通の振幅
# -----------------------------------------------------------------------------
phi = torch.nn.Parameter(
    2 * torch.pi * torch.rand(
        (N, N), dtype=torch.float32, device=DEVICE
    )
)

# A = exp(log_amplitude) > 0
log_amplitude = torch.nn.Parameter(
    torch.tensor(0.0, dtype=torch.float32, device=DEVICE)
)

optimizer = torch.optim.Adam(
    [phi, log_amplitude], lr=LR
)

loss_history = []
amplitude_history = []


# -----------------------------------------------------------------------------
# 5. 位相と振幅を同時最適化
# -----------------------------------------------------------------------------
for step in range(NUM_ITERS):
    optimizer.zero_grad()

    amplitude = torch.exp(log_amplitude)

    # 振幅一定・位相可変の入力光
    field_at_slm = amplitude * torch.exp(1j * phi)

    field_at_screen_A = propagation_A(field_at_slm)
    field_at_screen_B = propagation_B(field_at_slm)

    screen_intensity_A = torch.abs(field_at_screen_A) ** 2
    screen_intensity_B = torch.abs(field_at_screen_B) ** 2

    loss_A = mean_squared_error(target_intensity_A, screen_intensity_A)
    loss_B = mean_squared_error(target_intensity_B, screen_intensity_B)

    loss = loss_A + loss_B

    loss.backward()
    optimizer.step()

    loss_history.append(loss.item())
    amplitude_history.append(torch.exp(log_amplitude).item())

    if step % 100 == 0 or step == NUM_ITERS - 1:
        print(
            f"step {step:4d}, "
            f"loss = {loss.item():.6f}, "
            f"loss_A = {loss_A.item():.6f}, "
            f"loss_B = {loss_B.item():.6f}, "
            f"amplitude = {torch.exp(log_amplitude).item():.6f}"
        )


# -----------------------------------------------------------------------------
# 6. 最終結果
# -----------------------------------------------------------------------------
with torch.no_grad():
    final_amplitude = torch.exp(log_amplitude)

    final_field_at_slm = (
        final_amplitude * torch.exp(1j * phi)
    )

    final_field_at_screen_A = propagation_A(final_field_at_slm)
    final_field_at_screen_B = propagation_B(final_field_at_slm)

    final_screen_intensity_A = (
        torch.abs(final_field_at_screen_A) ** 2
    )
    final_screen_intensity_B = (
        torch.abs(final_field_at_screen_B) ** 2
    )

    final_loss_A = mean_squared_error(
        target_intensity_A, final_screen_intensity_A
    )
    final_loss_B = mean_squared_error(
        target_intensity_B, final_screen_intensity_B
    )

print(f"\nFinal amplitude: {final_amplitude.item():.6f}")
print(f"Final loss A: {final_loss_A.item():.6f}")
print(f"Final loss B: {final_loss_B.item():.6f}")


# -----------------------------------------------------------------------------
# 7. 保存用データ
# -----------------------------------------------------------------------------
target_A_np = target_intensity_A.detach().cpu().numpy()
target_B_np = target_intensity_B.detach().cpu().numpy()

recon_A_np = final_screen_intensity_A.detach().cpu().numpy()
recon_B_np = final_screen_intensity_B.detach().cpu().numpy()

phase_np = save_phase_hologram(
    phi,
    OUTPUT_DIR / "phase_hologram.npy",
    OUTPUT_DIR / "phase_hologram_preview.png",
)
np.save(OUTPUT_DIR / "reconstructed_A.npy", recon_A_np)
np.save(OUTPUT_DIR / "reconstructed_B.npy", recon_B_np)
np.save(
    OUTPUT_DIR / "optimized_amplitude.npy",
    np.array(final_amplitude.item()),
)

# -----------------------------------------------------------------------------
# 8. 再生像の品質評価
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
# 9. 再生画像の比較
#    それぞれの最大値で1に正規化する
# -----------------------------------------------------------------------------
fig, axes = plt.subplots(1, 4, figsize=(16, 4))

for i, (target, recon, label) in enumerate([
    (target_A_np, recon_A_np, "A"),
    (target_B_np, recon_B_np, "B"),
]):
    target_display = prepare_intensity_for_display(target, mode="clip")
    recon_display = prepare_intensity_for_display(recon, mode="clip")

    axes[2 * i].imshow(
        target_display, cmap="gray", vmin=0, vmax=1
    )
    axes[2 * i].set_title(f"Target {label}")

    axes[2 * i + 1].imshow(
        recon_display, cmap="gray", vmin=0, vmax=1
    )
    axes[2 * i + 1].set_title(f"Reconstructed {label}")

for ax in axes:
    ax.axis("off")

fig.tight_layout()
fig.savefig(
    OUTPUT_DIR / "inverse_result.png", dpi=150
)


# -----------------------------------------------------------------------------
# 10. 損失と振幅の推移
# -----------------------------------------------------------------------------
fig2, axes2 = plt.subplots(1, 2, figsize=(11, 4))

axes2[0].plot(loss_history)
axes2[0].set_xlabel("Iteration")
axes2[0].set_ylabel("Loss")
axes2[0].set_title("Optimization loss")
axes2[0].set_yscale("log")

axes2[1].plot(amplitude_history)
axes2[1].set_xlabel("Iteration")
axes2[1].set_ylabel("Amplitude")
axes2[1].set_title("Optimized amplitude")

fig2.tight_layout()
fig2.savefig(
    OUTPUT_DIR / "optimization_history.png", dpi=150
)

plt.show()

