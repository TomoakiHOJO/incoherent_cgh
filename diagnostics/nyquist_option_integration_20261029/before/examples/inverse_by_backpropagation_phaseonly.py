"""目標面から逆伝搬し、入力面を phase-only にする例。"""

import sys
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from optics.propagation import AngularSpectrum
from optics.experiment_utils import get_output_directory
from optics.image_utils import load_target_intensity, prepare_intensity_for_display
from optics.phase_utils import (
    plot_phase,
    save_phase_hologram,
    wrap_phase_tensor,
)


# -----------------------------------------------------------------------------
# 1. 計算条件
# -----------------------------------------------------------------------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

N = 1024
PITCH = 10e-6
WAVELENGTH = 633e-9
Z = 0.10

TARGET_IMAGE_PATH = PROJECT_ROOT / "data" / "targets" / "target_A.png"
OUTPUT_DIR = get_output_directory(PROJECT_ROOT, __file__)

cfg = SimpleNamespace(nx=N, ny=N, lambdas=WAVELENGTH)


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
# 3. 目標面の複素振幅を作る
# -----------------------------------------------------------------------------
# 強度 I = |U|^2 なので、振幅は sqrt(I)。
target_amplitude = torch.sqrt(target_intensity)

# 目標面の位相はすべて 0 rad に揃える。
#target_phase = torch.zeros_like(target_amplitude)

#目標面の位相にランダムな位相を加える場合は、以下のようにする。
random_phase = (
    2
    * torch.pi
    * torch.rand(
        (N, N),
        dtype=torch.float32,
        device=DEVICE,
    )
)
target_phase = random_phase

# U_target = A_target * exp(i * phi_target)
target_field = target_amplitude * torch.exp(1j * target_phase)


# -----------------------------------------------------------------------------
# 4. 目標面から入力面へ逆伝搬する
# -----------------------------------------------------------------------------
backward_propagation = AngularSpectrum(
    cfg=cfg,
    z=-Z,
    pitch_x=PITCH,
    pitch_y=PITCH,
).to(DEVICE)

field_at_input_before_constraint = backward_propagation(target_field)


# -----------------------------------------------------------------------------
# 5. phase-only 制約を加える
# -----------------------------------------------------------------------------
# 逆伝搬で得られた複素振幅から、位相だけを取り出す。
input_phase = wrap_phase_tensor(torch.angle(field_at_input_before_constraint))

# 入力振幅は全画素で1に固定する。
input_amplitude = torch.ones_like(input_phase)

# U_input = 1 * exp(i * phi_input)
field_at_input = input_amplitude * torch.exp(1j * input_phase)


# -----------------------------------------------------------------------------
# 6. phase-only 入力を目標面まで順伝搬する
# -----------------------------------------------------------------------------
forward_propagation = AngularSpectrum(
    cfg=cfg,
    z=Z,
    pitch_x=PITCH,
    pitch_y=PITCH,
).to(DEVICE)

reconstructed_field = forward_propagation(field_at_input)
reconstructed_intensity = torch.abs(reconstructed_field) ** 2


# -----------------------------------------------------------------------------
# 7. CPU の NumPy 配列に変換する
# -----------------------------------------------------------------------------
target_np = target_intensity.detach().cpu().numpy()
recon_np = reconstructed_intensity.detach().cpu().numpy()
amplitude_np = input_amplitude.detach().cpu().numpy()
phase_np = input_phase.detach().cpu().numpy()


# -----------------------------------------------------------------------------
# 8. 表示用に正規化する
# -----------------------------------------------------------------------------
target_for_display = prepare_intensity_for_display(target_np, mode="max")
recon_for_display = prepare_intensity_for_display(recon_np, mode="max")
amplitude_for_display = prepare_intensity_for_display(amplitude_np, mode="clip")


# -----------------------------------------------------------------------------
# 9. phase-only ホログラムを保存する
# -----------------------------------------------------------------------------
phase_np = save_phase_hologram(
    phase_np,
    OUTPUT_DIR / "phase_hologram_phaseonly.npy",
    OUTPUT_DIR / "phase_hologram_phaseonly_preview.png",
)


# -----------------------------------------------------------------------------
# 10. 結果を表示する
# -----------------------------------------------------------------------------
fig, axes = plt.subplots(1, 4, figsize=(16, 4))

axes[0].imshow(
    target_for_display,
    cmap="Reds",
    vmin=0.0,
    vmax=1.0,
)
axes[0].set_title("Target intensity")
axes[0].axis("off")

axes[1].imshow(
    recon_for_display,
    cmap="Reds",
    vmin=0.0,
    vmax=1.0,
)
axes[1].set_title("Reconstructed intensity")
axes[1].axis("off")

axes[2].imshow(
    amplitude_for_display,
    cmap="gray",
    vmin=0.0,
    vmax=1.0,
)
axes[2].set_title("Input amplitude = 1")
axes[2].axis("off")

plot_phase(axes[3], phase_np, title="Input phase")
axes[3].axis("off")

fig.tight_layout()
fig.savefig(
    OUTPUT_DIR / "inverse_by_backpropagation_phaseonly_random.png",
    dpi=150,
)

plt.show()
