import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from optics.experiment_utils import coherent_adam_uses_fused, get_output_directory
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
from optics.shifted_asm_patch import ShiftedASMPatchPropagator
from optics.shifted_asm_patch_recompute import RecomputedPatchMSE
from optics.tiled_shifted_asm_sequential import SequentialTiledShiftedAngularSpectrum


# -----------------------------------------------------------------------------
# 1. 計算条件
# -----------------------------------------------------------------------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

N = 256
TILE_SIZE = 64
PITCH = 10e-6
WAVELENGTH = 633e-9
Z = 0.03

PAD_FACTOR = 2
BANDLIMIT = True
MASK_TYPE = "hard"  # "hard", "soft", or "inward"
BOUNDARY_WEIGHT = 0.5  # hard only: 0, 0.5, or 1
MASK_DELTA_PIXELS = 16.0  # soft/inward half width in gradient/pitch units
NYQUIST_AVERAGE = False  # opt in to averaging +/- Nyquist endpoints

NUM_ITERS = 2000
LR = 0.05

TARGET_IMAGE_PATH = PROJECT_ROOT / "data" / "targets" / "pepper.tiff"
parser = argparse.ArgumentParser(description="Coherent full-screen tiled shifted ASM optimization")
parser.add_argument("--gradient-mode", choices=("direct", "memory"), default="direct")
parser.add_argument("--size", type=int, default=N)
parser.add_argument("--tile-size", type=int, default=TILE_SIZE)
parser.add_argument("--steps", type=int, default=NUM_ITERS)
parser.add_argument("--seed", type=int, default=None)
parser.add_argument("--output-dir", type=Path)
args = parser.parse_args()
N, TILE_SIZE, NUM_ITERS = args.size, args.tile_size, args.steps
if N < 11 or TILE_SIZE < 1 or N % TILE_SIZE or NUM_ITERS < 1:
    parser.error("size must be at least 11 and divisible by tile-size, and steps must be positive")
memory_mode = args.gradient_mode == "memory"
if memory_mode and not BANDLIMIT:
    parser.error("memory mode requires band limiting")
if args.seed is not None:
    torch.manual_seed(args.seed)
output_name = "inverseAwithtile_sequential_memory" if memory_mode else __file__
OUTPUT_DIR = args.output_dir or get_output_directory(PROJECT_ROOT, output_name)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# -----------------------------------------------------------------------------
# 2. 目標強度を読み込む（平均強度の正規化はしない）
# -----------------------------------------------------------------------------
target_intensity = load_target_intensity(
    TARGET_IMAGE_PATH,
    N,
    DEVICE,
    channel="red",
    normalization=None,
)
print(f"target_intensity: mean={target_intensity.mean():.6f}")


# -----------------------------------------------------------------------------
# 3. 逐次タイルShifted ASMによる1面伝搬
# -----------------------------------------------------------------------------
propagation_options = dict(
    field_size=N,
    tile_size=TILE_SIZE,
    wavelength=WAVELENGTH,
    z=Z,
    pitch=PITCH,
    pad_factor=PAD_FACTOR,
    bandlimit=BANDLIMIT,
    mask_type=MASK_TYPE,
    boundary_weight=BOUNDARY_WEIGHT,
    mask_delta_pixels=MASK_DELTA_PIXELS,
    nyquist_average=NYQUIST_AVERAGE,
)
if memory_mode:
    patch = ShiftedASMPatchPropagator(patch_size=TILE_SIZE, **propagation_options).to(DEVICE)
    objective = RecomputedPatchMSE(patch, cache_base_transfer=True, memory_priority=True)
else:
    propagation = SequentialTiledShiftedAngularSpectrum(**propagation_options).to(DEVICE)


# -----------------------------------------------------------------------------
# 4. 最適化変数：位相 + 全画素共通の振幅
# -----------------------------------------------------------------------------
phi = torch.nn.Parameter(
    2 * torch.pi * torch.rand(
        (N, N), dtype=torch.float32, device=DEVICE
    )
)

log_amplitude = torch.nn.Parameter(
    torch.tensor(0.0, dtype=torch.float32, device=DEVICE)
)

adam_fused = coherent_adam_uses_fused(args.gradient_mode, DEVICE)
optimizer = torch.optim.Adam([phi, log_amplitude], lr=LR, fused=adam_fused or None)

loss_history = []
amplitude_history = []


# -----------------------------------------------------------------------------
# 5. 位相と振幅を同時最適化
# -----------------------------------------------------------------------------
for step in range(NUM_ITERS):
    optimizer.zero_grad(set_to_none=True)
    if memory_mode:
        loss = objective.full_loss_backward(phi, log_amplitude, target_intensity)
    else:
        amplitude = torch.exp(log_amplitude)
        field_at_slm = amplitude * torch.exp(1j * phi)
        field_at_screen = propagation(field_at_slm)
        screen_intensity = torch.abs(field_at_screen) ** 2
        loss = mean_squared_error(target_intensity, screen_intensity)
        loss.backward()
    optimizer.step()

    loss_history.append(loss.item())
    amplitude_history.append(torch.exp(log_amplitude).item())

    if step % 100 == 0 or step == NUM_ITERS - 1:
        print(
            f"step {step:4d}, "
            f"loss = {loss.item():.6f}, "
            f"amplitude = {torch.exp(log_amplitude).item():.6f}"
        )


# -----------------------------------------------------------------------------
# 6. 最終結果
# -----------------------------------------------------------------------------
with torch.no_grad():
    final_amplitude = torch.exp(log_amplitude)
    if memory_mode:
        final_screen_intensity = objective.full_intensity(phi, log_amplitude, target_intensity)
    else:
        final_field_at_slm = final_amplitude * torch.exp(1j * phi)
        final_field_at_screen = propagation(final_field_at_slm)
        final_screen_intensity = torch.abs(final_field_at_screen) ** 2
    final_loss = mean_squared_error(
        target_intensity, final_screen_intensity
    )

print(f"\nFinal amplitude: {final_amplitude.item():.6f}")
print(f"Final loss: {final_loss.item():.6f}")


# -----------------------------------------------------------------------------
# 7. 保存用データ
# -----------------------------------------------------------------------------
with (OUTPUT_DIR / "run_config.json").open("w", encoding="utf-8") as file:
    json.dump({
        **propagation_options,
        "gradient_mode": args.gradient_mode,
        "transfer_phase_dtype": "float32" if memory_mode else "float64",
        "loss": "full-screen intensity MSE",
        "optimizer_updates_per_iteration": 1,
        "adam_fused": adam_fused,
        "fft_backend": objective.adjoint_fft.backend(DEVICE) if memory_mode else "torch",
        "device": DEVICE,
        "torch_version": str(torch.__version__),
        "cuda_version": torch.version.cuda,
        "steps": NUM_ITERS,
        "learning_rate": LR,
        "phase_seed": args.seed,
        "target": str(TARGET_IMAGE_PATH),
    }, file, indent=2)

target_np = target_intensity.detach().cpu().numpy()
recon_np = final_screen_intensity.detach().cpu().numpy()

save_phase_hologram(
    phi,
    OUTPUT_DIR / "phase_hologram.npy",
    OUTPUT_DIR / "phase_hologram_preview.png",
)
np.save(OUTPUT_DIR / "reconstructed_A.npy", recon_np)
np.save(
    OUTPUT_DIR / "optimized_amplitude.npy",
    np.array(final_amplitude.item()),
)


# -----------------------------------------------------------------------------
# 8. 再生像の品質評価
# -----------------------------------------------------------------------------
target_stats = compute_intensity_statistics(target_np)
reconstructed_stats = compute_intensity_statistics(recon_np)
metrics = compute_image_metrics(target_np, recon_np, data_range=1.0)
psnr_text = (
    "inf" if np.isinf(metrics["psnr"]) else f"{metrics['psnr']:.8g}"
)

print("\n=== Reconstruction Quality ===")
print("\n[Plane A]")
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

quality_results = {
    "data_range": 1.0,
    "planes": {
        "A": {
            "target_path": str(TARGET_IMAGE_PATH),
            "reconstructed_path": str(
                OUTPUT_DIR / "reconstructed_A.npy"
            ),
            "target_statistics": target_stats,
            "reconstructed_statistics": reconstructed_stats,
            "metrics": {
                name: json_safe_number(value)
                for name, value in metrics.items()
            },
        }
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
# -----------------------------------------------------------------------------
target_display = prepare_intensity_for_display(target_np, mode="clip")
recon_display = prepare_intensity_for_display(recon_np, mode="clip")

fig, axes = plt.subplots(1, 2, figsize=(8, 4))

axes[0].imshow(target_display, cmap="gray", vmin=0, vmax=1)
axes[0].set_title("Target A")
axes[1].imshow(recon_display, cmap="gray", vmin=0, vmax=1)
axes[1].set_title("Reconstructed A")

for ax in axes:
    ax.axis("off")

fig.tight_layout()
fig.savefig(OUTPUT_DIR / "inverse_result.png", dpi=150)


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
fig2.savefig(OUTPUT_DIR / "optimization_history.png", dpi=150)

plt.show()
