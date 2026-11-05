"""Compare random-patch prediction with a crop of the grid-assembled field."""
from pathlib import Path
import json
import sys
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from optics.shifted_asm import tiled_shifted_asm
from optics.shifted_asm_patch import propagate_to_patch

torch.set_num_threads(1)
folder = ROOT / "outputs/inverseAwithtile_random_patch"
phase = torch.tensor(np.load(folder / "phase_hologram.npy"), dtype=torch.float64)
amplitude = float(np.load(folder / "optimized_amplitude.npy").item())
field = amplitude * torch.exp(1j * phase)
params = dict(wavelength=633e-9, z=.03, pitch=1e-5)
results = []
with torch.no_grad():
    for pad in [2, 8]:
        full = tiled_shifted_asm(field, tile_size=64, pad_factor=pad, **params)
        for top, left in [(64,64), (65,65), (96,96)]:
            prediction = propagate_to_patch(field, top, left, tile_size=64,
                                            patch_size=64, pad_factor=pad, **params)
            crop = full[top:top+64, left:left+64]
            results.append(dict(pad_factor=pad, top=top, left=left,
                                patch_mean_intensity=prediction.abs().square().mean().item(),
                                grid_crop_mean_intensity=crop.abs().square().mean().item(),
                                relative_field_difference=float(torch.linalg.vector_norm(prediction-crop) / torch.linalg.vector_norm(crop))))
output = Path(__file__).with_name("patch_consistency.json")
output.write_text(json.dumps(results, indent=2), encoding="utf-8")
print(output.read_text())
