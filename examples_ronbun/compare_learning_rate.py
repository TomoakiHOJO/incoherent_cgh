import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from optics.coherent_inverse import coherent_mse_step
from optics.experiment_utils import (
    coherent_adam_uses_fused,
    get_output_directory,
    scheduled_learning_rate,
)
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
from optics.phase_utils import (
    make_initial_phase,
    save_phase_hologram,
)
from optics.propagation import (
    AngularSpectrum,
    MemoryEfficientAngularSpectrum,
)


# -----------------------------------------------------------------------------
# 1. 計算条件
# -----------------------------------------------------------------------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

N = 256
PITCH = 10e-6
WAVELENGTH = 633e-9
Z = 0.05

NUM_ITERS = 5000
LR = 0.1
USE_LEARNING_RATE_SCHEDULE = False

INITIAL_PHASE = "random"  # "random" or "zero"
SEED = 42

TARGET_IMAGE_PATH = (
    PROJECT_ROOT / "data" / "targets" / "pepper.tiff"
)

parser = argparse.ArgumentParser(
    description="Coherent ASM learning rate comparison"
)

parser.add_argument(
    "--gradient-mode",
    choices=("direct", "memory"),
    default="direct",
)

gradient_mode = parser.parse_args().gradient_mode

# 出力先の設定
output_name = Path(__file__).stem

if gradient_mode == "memory":
    output_name += "_memory"

OUTPUT_DIR = get_output_directory(
    PROJECT_ROOT,
    output_name,
    output_root="outputs/examples_ronbun",
)

schedule = (
    "cosine" if USE_LEARNING_RATE_SCHEDULE else "fixed"
)

OUTPUT_DIR = OUTPUT_DIR / f"{schedule}_lr_{LR:g}"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

cfg = SimpleNamespace(
    nx=N,
    ny=N,
    lambdas=WAVELENGTH,
)

print(f"Device: {DEVICE}")
print(f"Gradient mode: {gradient_mode}")
print(f"Learning rate: {LR}")
print(f"Learning rate schedule: {schedule}")
print(f"Iterations: {NUM_ITERS}")
print(f"Output directory: {OUTPUT_DIR}")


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

print(
    f"target_intensity: "
    f"mean={target_intensity.mean():.6f}"
)


# -----------------------------------------------------------------------------
# 3. 伝搬器
# -----------------------------------------------------------------------------
propagation_type = (
    MemoryEfficientAngularSpectrum
    if gradient_mode == "memory"
    else AngularSpectrum
)

propagation = propagation_type(
    cfg=cfg,
    z=Z,
    pitch_x=PITCH,
    pitch_y=PITCH,
    pad_factor=2,
    transfer_phase_dtype=torch.float32,
).to(DEVICE)


# -----------------------------------------------------------------------------
# 4. 最適化変数：位相 + 全画素共通の振幅
# -----------------------------------------------------------------------------
phi = torch.nn.Parameter(
    make_initial_phase(
        N,
        DEVICE,
        INITIAL_PHASE,
        seed=SEED,
    )
)

log_amplitude = torch.nn.Parameter(
    torch.tensor(
        0.0,
        dtype=torch.float32,
        device=DEVICE,
    )
)

adam_fused = coherent_adam_uses_fused(
    gradient_mode,
    DEVICE,
)

optimizer = torch.optim.Adam(
    [phi, log_amplitude],
    lr=LR,
    fused=adam_fused or None,
)

loss_history = []
amplitude_history = []
lr_history = []
time_history = []


# -----------------------------------------------------------------------------
# 5. 位相と振幅を同時最適化
# -----------------------------------------------------------------------------
training_buffers = SimpleNamespace()

if DEVICE == "cuda":
    torch.cuda.synchronize()

start_time = time.perf_counter()

for step in range(NUM_ITERS):

    # 学習率の設定
    current_lr = scheduled_learning_rate(
        step,
        LR,
        NUM_ITERS,
        use_schedule=USE_LEARNING_RATE_SCHEDULE,
    )

    for group in optimizer.param_groups:
        group["lr"] = current_lr

    # 順伝播・逆伝播・Adamによる更新
    loss = coherent_mse_step(
        optimizer,
        phi,
        log_amplitude,
        propagation,
        target_intensity,
        training_buffers,
        release_intermediates=gradient_mode == "memory",
        set_to_none=True,
    )

    # 履歴の記録
    loss_value = loss.item()
    amplitude_value = torch.exp(log_amplitude).item()
    elapsed_time = time.perf_counter() - start_time

    loss_history.append(loss_value)
    amplitude_history.append(amplitude_value)
    lr_history.append(current_lr)
    time_history.append(elapsed_time)

    if step % 100 == 0 or step == NUM_ITERS - 1:
        print(
            f"step {step:4d}, "
            f"lr = {current_lr:.8f}, "
            f"loss = {loss_value:.8e}, "
            f"amplitude = {amplitude_value:.6f}, "
            f"time = {elapsed_time:.3f}s"
        )

if DEVICE == "cuda":
    torch.cuda.synchronize()

training_time = time.perf_counter() - start_time


# -----------------------------------------------------------------------------
# 6. 最終結果
# -----------------------------------------------------------------------------
with torch.no_grad():
    final_amplitude = torch.exp(log_amplitude)

    final_field_at_slm = (
        final_amplitude * torch.exp(1j * phi)
    )

    final_field_at_screen = propagation(
        final_field_at_slm
    )

    final_screen_intensity = (
        torch.abs(final_field_at_screen) ** 2
    )

    final_loss = mean_squared_error(
        target_intensity,
        final_screen_intensity,
    )

print(f"\nFinal amplitude: {final_amplitude.item():.6f}")
print(f"Final loss: {final_loss.item():.8e}")
print(f"Training time: {training_time:.3f}s")


# -----------------------------------------------------------------------------
# 7. 保存用データ
# -----------------------------------------------------------------------------
target_np = target_intensity.detach().cpu().numpy()
recon_np = final_screen_intensity.detach().cpu().numpy()

# ホログラム
save_phase_hologram(
    phi,
    OUTPUT_DIR / "phase_hologram.npy",
    OUTPUT_DIR / "phase_hologram_preview.png",
)

# 再生強度
np.save(
    OUTPUT_DIR / "reconstructed_A.npy",
    recon_np,
)

# 最終振幅
np.save(
    OUTPUT_DIR / "optimized_amplitude.npy",
    np.array(final_amplitude.item()),
)

# 損失履歴
np.save(
    OUTPUT_DIR / "loss_history.npy",
    np.array(loss_history),
)

# 振幅履歴
np.save(
    OUTPUT_DIR / "amplitude_history.npy",
    np.array(amplitude_history),
)

# 学習率履歴
np.save(
    OUTPUT_DIR / "lr_history.npy",
    np.array(lr_history),
)

# 経過時間の履歴
np.save(
    OUTPUT_DIR / "time_history.npy",
    np.array(time_history),
)

# 全履歴をCSVとしても保存
history = np.column_stack([
    np.arange(NUM_ITERS),
    loss_history,
    amplitude_history,
    lr_history,
    time_history,
])

np.savetxt(
    OUTPUT_DIR / "optimization_history.csv",
    history,
    delimiter=",",
    header=(
        "step,loss,amplitude,"
        "learning_rate,elapsed_seconds"
    ),
    comments="",
    fmt=["%d", "%.10e", "%.10e", "%.10e", "%.10e"],
)

# 実験条件
with (OUTPUT_DIR / "run_config.json").open(
    "w",
    encoding="utf-8",
) as file:
    json.dump(
        {
            "device": DEVICE,
            "gradient_mode": gradient_mode,
            "adam_fused": adam_fused,
            "fft_backend": (
                propagation.fft.backend(DEVICE)
                if gradient_mode == "memory"
                else "torch"
            ),
            "n": N,
            "pitch_metres": PITCH,
            "wavelength_metres": WAVELENGTH,
            "distance_metres": Z,
            "pad_factor": 2,
            "transfer_phase_dtype": "float32",
            "transfer_dtype": "complex64",
            "field_dtype": "complex64",
            "num_iters": NUM_ITERS,
            "learning_rate": LR,
            "learning_rate_schedule": schedule,
            "use_learning_rate_schedule": (
                USE_LEARNING_RATE_SCHEDULE
            ),
            "initial_phase": INITIAL_PHASE,
            "seed": SEED,
            "target_image_path": str(TARGET_IMAGE_PATH),
            "final_loss": json_safe_number(
                final_loss.item()
            ),
            "final_amplitude": json_safe_number(
                final_amplitude.item()
            ),
            "training_time_seconds": training_time,
        },
        file,
        indent=2,
        ensure_ascii=False,
    )


# -----------------------------------------------------------------------------
# 8. 再生像の品質評価
# -----------------------------------------------------------------------------
target_stats = compute_intensity_statistics(
    target_np
)

reconstructed_stats = compute_intensity_statistics(
    recon_np
)

metrics = compute_image_metrics(
    target_np,
    recon_np,
    data_range=1.0,
)

psnr_text = (
    "inf"
    if np.isinf(metrics["psnr"])
    else f"{metrics['psnr']:.8g}"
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
    "w",
    encoding="utf-8",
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
target_display = prepare_intensity_for_display(
    target_np,
    mode="clip",
)

recon_display = prepare_intensity_for_display(
    recon_np,
    mode="clip",
)

fig, axes = plt.subplots(
    1, 2,
    figsize=(8, 4),
)

axes[0].imshow(
    target_display,
    cmap="gray",
    vmin=0,
    vmax=1,
)
axes[0].set_title("Target A")

axes[1].imshow(
    recon_display,
    cmap="gray",
    vmin=0,
    vmax=1,
)
axes[1].set_title("Reconstructed A")

for ax in axes:
    ax.axis("off")

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "inverse_result.png",
    dpi=150,
)

plt.close(fig)


# -----------------------------------------------------------------------------
# 10. 損失・振幅・学習率の推移
# -----------------------------------------------------------------------------
fig2, axes2 = plt.subplots(
    1, 3,
    figsize=(15, 4),
)

steps = np.arange(NUM_ITERS)

# 損失
axes2[0].plot(steps, loss_history)
axes2[0].set_xlabel("Iteration")
axes2[0].set_ylabel("Loss")
axes2[0].set_title("Optimization loss")
axes2[0].set_yscale("log")

# 振幅
axes2[1].plot(steps, amplitude_history)
axes2[1].set_xlabel("Iteration")
axes2[1].set_ylabel("Amplitude")
axes2[1].set_title("Optimized amplitude")

# 学習率
axes2[2].plot(steps, lr_history)
axes2[2].set_xlabel("Iteration")
axes2[2].set_ylabel("Learning rate")
axes2[2].set_title("Learning rate schedule")

fig2.tight_layout()

fig2.savefig(
    OUTPUT_DIR / "optimization_history.png",
    dpi=150,
)

plt.close(fig2)

print(f"\nResults saved to: {OUTPUT_DIR}")