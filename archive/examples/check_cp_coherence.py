import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import matplotlib.pyplot as plt
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from optics.propagation import AngularSpectrum
from archive.optics.compressive_propagation import CompressivePropagationRandom
from optics.experiment_utils import get_output_directory
from optics.image_utils import mean_squared_error, prepare_intensity_for_display


# -----------------------------------------------------------------------------
# 1. 計算条件
# -----------------------------------------------------------------------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

N = 256
PITCH = 10e-6
WAVELENGTH = 633e-9
Z = 0.10

cfg = SimpleNamespace(
    nx=N,
    ny=N,
    lambdas=WAVELENGTH,
)

OUTPUT_DIR = get_output_directory(PROJECT_ROOT, __file__)


# -----------------------------------------------------------------------------
# 2. 比較に使う同じ phase hologram を作る
# -----------------------------------------------------------------------------
# ここでは forward model の違いだけ見たいので、
# hologram は最適化せず、固定したランダム位相を使う。
torch.manual_seed(0)

phi = (
    2
    * torch.pi
    * torch.rand(
        (N, N),
        dtype=torch.float32,
        device=DEVICE,
    )
)


# -----------------------------------------------------------------------------
# 3. 通常の coherent propagation
# -----------------------------------------------------------------------------
coherent_propagation = AngularSpectrum(
    cfg=cfg,
    z=Z,
    pitch_x=PITCH,
    pitch_y=PITCH,
).to(DEVICE)

field_at_slm = torch.exp(1j * phi)

field_at_screen = coherent_propagation(
    field_at_slm
)

coherent_intensity = (
    torch.abs(field_at_screen) ** 2
)


# -----------------------------------------------------------------------------
# 4. CP-R: coherent limit
#
# D = 1 pixel
# M = 1
#
# 論文では coherent case をこの条件で扱っている。
# -----------------------------------------------------------------------------
cp_coherent_limit = CompressivePropagationRandom(
    cfg=cfg,
    z=Z,
    pitch_x=PITCH,
    pitch_y=PITCH,
    num_wavefronts=1,
    pupil_diameter_pixels=1,
).to(DEVICE)

cp_coherent_intensity = cp_coherent_limit(
    phi
)


# -----------------------------------------------------------------------------
# 5. coherent propagation と CP-R coherent limit を比較
# -----------------------------------------------------------------------------
coherent_norm = (
    coherent_intensity
    / (coherent_intensity.mean() + 1e-8)
)

cp_coherent_norm = (
    cp_coherent_intensity
    / (cp_coherent_intensity.mean() + 1e-8)
)

difference = (
    coherent_norm
    - cp_coherent_norm
)

rmse = torch.sqrt(
    mean_squared_error(coherent_norm, cp_coherent_norm)
)

print("=== Coherent limit check ===")
print(
    f"RMSE between normal coherent propagation "
    f"and CP-R (D=1, M=1): {rmse.item():.6f}"
)


# -----------------------------------------------------------------------------
# 6. pupil diameter を広げる
# -----------------------------------------------------------------------------
PUPIL_DIAMETERS = [
    1,
    2,
    5,
    10,
    30,
    90,
]

# pupil の効果を安定して見たいので、
# D > 1 ではある程度多くの random wavefront を平均する。
NUM_WAVEFRONTS = 100

cp_results = {}

for diameter in PUPIL_DIAMETERS:

    # D=1は coherent limit を見るため M=1 とする。
    if diameter == 1:
        m = 1
    else:
        m = NUM_WAVEFRONTS

    print(
        f"Calculating D={diameter}, M={m}"
    )

    cp = CompressivePropagationRandom(
        cfg=cfg,
        z=Z,
        pitch_x=PITCH,
        pitch_y=PITCH,
        num_wavefronts=m,
        pupil_diameter_pixels=diameter,
    ).to(DEVICE)

    intensity = cp(phi)

    cp_results[diameter] = intensity


# -----------------------------------------------------------------------------
# 7. CPU に戻して表示用に正規化
# -----------------------------------------------------------------------------
coherent_np = (
    coherent_intensity
    .detach()
    .cpu()
    .numpy()
)

coherent_display = prepare_intensity_for_display(coherent_np, mode="max")


cp_display = {}

for diameter, intensity in cp_results.items():

    intensity_np = (
        intensity
        .detach()
        .cpu()
        .numpy()
    )

    display = prepare_intensity_for_display(intensity_np, mode="max")

    cp_display[diameter] = display


# -----------------------------------------------------------------------------
# 8. coherent limit の比較
# -----------------------------------------------------------------------------
fig1, axes = plt.subplots(
    1,
    3,
    figsize=(10, 3.5),
)

axes[0].imshow(
    coherent_display,
    cmap="inferno",
    vmin=0.0,
    vmax=1.0,
)
axes[0].set_title("Normal coherent")
axes[0].axis("off")

axes[1].imshow(
    cp_display[1],
    cmap="inferno",
    vmin=0.0,
    vmax=1.0,
)
axes[1].set_title("CP-R D=1, M=1")
axes[1].axis("off")

difference_np = (
    difference
    .detach()
    .cpu()
    .numpy()
)

axes[2].imshow(
    difference_np,
    cmap="gray",
)
axes[2].set_title(
    f"Difference\nRMSE={rmse.item():.4f}"
)
axes[2].axis("off")

fig1.tight_layout()

fig1.savefig(
    OUTPUT_DIR
    / "cp_coherent_limit_check.png",
    dpi=150,
)


# -----------------------------------------------------------------------------
# 9. pupil diameter の比較
# -----------------------------------------------------------------------------
fig2, axes = plt.subplots(
    1,
    len(PUPIL_DIAMETERS),
    figsize=(14, 3.5),
)

for ax, diameter in zip(
    axes,
    PUPIL_DIAMETERS,
):

    ax.imshow(
        cp_display[diameter],
        cmap="inferno",
        vmin=0.0,
        vmax=1.0,
    )

    if diameter == 1:
        title = "D=1\nM=1"
    else:
        title = (
            f"D={diameter}\n"
            f"M={NUM_WAVEFRONTS}"
        )

    ax.set_title(title)
    ax.axis("off")

fig2.tight_layout()

fig2.savefig(
    OUTPUT_DIR
    / "cp_pupil_diameter_comparison.png",
    dpi=150,
)

plt.show()
