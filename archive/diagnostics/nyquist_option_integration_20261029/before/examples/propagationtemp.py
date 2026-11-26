import sys
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from optics.experiment_utils import get_output_directory
from optics.image_utils import prepare_intensity_for_display
from optics.propagation import AngularSpectrum


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
PITCH = 10e-6
WAVELENGTH = 633e-9
DISTANCES = (0.03, 0.05)

SLM_DIR = PROJECT_ROOT / "outputs" / "inverseAandBsinpuku"
OUTPUT_DIR = get_output_directory(PROJECT_ROOT, __file__)

phase = torch.tensor(
    np.load(SLM_DIR / "phase_hologram.npy"),
    dtype=torch.float32,
    device=DEVICE,
)
amplitude = 1
field_at_slm = amplitude * torch.exp(1j * phase)

nx, ny = phase.shape
cfg = SimpleNamespace(nx=nx, ny=ny, lambdas=WAVELENGTH)


def propagate_without_crop(field, z):
    propagation = AngularSpectrum(
        cfg, z, PITCH, PITCH, pad_factor=2
    ).to(DEVICE)

    padded_field = field.new_zeros((2 * nx, 2 * ny))
    offset_x = nx // 2
    offset_y = ny // 2
    padded_field[offset_x:offset_x + nx, offset_y:offset_y + ny] = field

    return torch.fft.ifft2(torch.fft.fft2(padded_field) * propagation.otf)


fig, axes = plt.subplots(1, len(DISTANCES), figsize=(10, 5))

with torch.no_grad():
    for ax, z in zip(axes, DISTANCES):
        propagated = propagate_without_crop(field_at_slm, z)
        intensity = propagated.abs().square()
        intensity = prepare_intensity_for_display(intensity, mode="clip")

        ax.imshow(intensity, cmap="gray", vmin=0, vmax=1)
        ax.set_title(f"z = {z:g} m ({2 * nx} x {2 * ny})")
        ax.axis("off")

fig.tight_layout()
fig.savefig(OUTPUT_DIR / "padded_propagation.png", dpi=150)
plt.show()
