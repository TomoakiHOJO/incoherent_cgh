import sys
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import torch


# -----------------------------------------------------------------------------
# 0. Project
# -----------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from optics.compressive_propagation import CompressivePropagationRandom
from optics.experiment_utils import get_output_directory
from optics.image_utils import (
    load_target_intensity,
    mean_squared_error,
    prepare_intensity_for_display,
)
from optics.phase_utils import (
    plot_phase,
    save_phase_hologram
)


# -----------------------------------------------------------------------------
# 1. Conditions
# -----------------------------------------------------------------------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

N = 256
PITCH = 10e-6
WAVELENGTH = 633e-9
Z = 0.10

# CP-R
NUM_WAVEFRONTS_TRAIN = 30
NUM_WAVEFRONTS_EVAL = 300

PUPIL_DIAMETER = 10

# optimization
NUM_ITERS = 1000
LR = 0.05

TARGET_PATH = (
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

print(f"device = {DEVICE}")


# -----------------------------------------------------------------------------
# 2. Load target intensity
# -----------------------------------------------------------------------------
target_intensity = load_target_intensity(
    TARGET_PATH,
    N,
    DEVICE,
    channel="grayscale",
    normalization="mean",
)


# -----------------------------------------------------------------------------
# 3. CP-R forward model for optimization
# -----------------------------------------------------------------------------
cp_train = CompressivePropagationRandom(
    cfg=cfg,
    z=Z,
    pitch_x=PITCH,
    pitch_y=PITCH,
    num_wavefronts=NUM_WAVEFRONTS_TRAIN,
    pupil_diameter_pixels=PUPIL_DIAMETER,
).to(DEVICE)


# -----------------------------------------------------------------------------
# 4. Phase-only hologram
# -----------------------------------------------------------------------------
phi = torch.nn.Parameter(
    2
    * torch.pi
    * torch.rand(
        (N, N),
        dtype=torch.float32,
        device=DEVICE,
    )
)

optimizer = torch.optim.Adam(
    [phi],
    lr=LR,
)

loss_history = []


# -----------------------------------------------------------------------------
# 5. Optimization
# -----------------------------------------------------------------------------
for step in range(NUM_ITERS):

    optimizer.zero_grad()

    # -------------------------------------------------------------
    # CP-R forward propagation
    #
    # cp_train(phi) の内部では、
    # 毎回 M 個の random wavefront が新しく生成される。
    # -------------------------------------------------------------
    predicted_intensity = cp_train(
        phi
    )

    # -------------------------------------------------------------
    # MSE
    # -------------------------------------------------------------
    loss = mean_squared_error(target_intensity, predicted_intensity)

    # -------------------------------------------------------------
    # Gradient + Adam
    # -------------------------------------------------------------
    loss.backward()

    optimizer.step()

    loss_history.append(
        loss.item()
    )

    if step % 50 == 0:
        print(
            f"step = {step:4d}, "
            f"loss = {loss.item():.6f}"
        )


# -----------------------------------------------------------------------------
# 6. Evaluation
#
# 学習時 M=30 よりも多い M=300 を使って、
# stochastic fluctuation を小さくして評価する。
# -----------------------------------------------------------------------------
cp_eval = CompressivePropagationRandom(
    cfg=cfg,
    z=Z,
    pitch_x=PITCH,
    pitch_y=PITCH,
    num_wavefronts=NUM_WAVEFRONTS_EVAL,
    pupil_diameter_pixels=PUPIL_DIAMETER,
).to(DEVICE)


with torch.no_grad():

    reconstructed_intensity = cp_eval(
        phi
    )

    evaluation_mse = mean_squared_error(
        target_intensity, reconstructed_intensity
    )

print(
    f"evaluation MSE "
    f"(M={NUM_WAVEFRONTS_EVAL}) "
    f"= {evaluation_mse.item():.6f}"
)


# -----------------------------------------------------------------------------
# 7. Convert to numpy
# -----------------------------------------------------------------------------
target_np = (
    target_intensity
    .detach()
    .cpu()
    .numpy()
)

reconstructed_np = (
    reconstructed_intensity
    .detach()
    .cpu()
    .numpy()
)

phase_np = (
    phi
    .detach()
    .cpu()
    .numpy()
)


# -----------------------------------------------------------------------------
# 8. Display normalization
# -----------------------------------------------------------------------------
target_display = prepare_intensity_for_display(target_np, mode="max")
reconstructed_display = prepare_intensity_for_display(
    reconstructed_np, mode="max"
)

phase_np = save_phase_hologram(
    phase_np,
    OUTPUT_DIR / "phase_hologram.npy",
    OUTPUT_DIR / "phase_hologram_preview.png",
)


# -----------------------------------------------------------------------------
# 9. Results
# -----------------------------------------------------------------------------
fig, axes = plt.subplots(
    1,
    3,
    figsize=(11, 3.5),
)


axes[0].imshow(
    target_display,
    cmap="gray",
    vmin=0,
    vmax=1,
)
axes[0].set_title("Target")
axes[0].axis("off")


axes[1].imshow(
    reconstructed_display,
    cmap="inferno",
    vmin=0,
    vmax=1,
)
axes[1].set_title(
    f"CP-R reconstruction\n"
    f"D={PUPIL_DIAMETER}, "
    f"M={NUM_WAVEFRONTS_EVAL}"
)
axes[1].axis("off")


plot_phase(axes[2], phase_np, title="Phase hologram")
axes[2].axis("off")


fig.tight_layout()

fig.savefig(
    OUTPUT_DIR
    / "inverse_cp_r_result.png",
    dpi=150,
)


# -----------------------------------------------------------------------------
# 10. Loss curve
# -----------------------------------------------------------------------------
fig_loss = plt.figure(
    figsize=(6, 4)
)

plt.plot(
    loss_history
)

plt.xlabel("Iteration")
plt.ylabel("MSE")
plt.title("CP-R optimization loss")

plt.tight_layout()

fig_loss.savefig(
    OUTPUT_DIR
    / "inverse_cp_r_loss.png",
    dpi=150,
)

plt.show()
