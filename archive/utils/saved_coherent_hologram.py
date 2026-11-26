"""Load saved coherent holograms with the established file format."""

import hashlib
from types import SimpleNamespace

import numpy as np
import torch

from optics.image_utils import load_target_intensity
from optics.propagation import AngularSpectrum


def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()


def load_input(folder):
    phase = torch.from_numpy(np.load(folder/"phase_hologram.npy")).float()
    amplitude = float(np.load(folder/"optimized_amplitude.npy"))
    return amplitude*torch.exp(1j*phase)


def target(cfg):
    return load_target_intensity(cfg["target_image_path"], cfg["n"], "cpu", channel="red", normalization=None).numpy()


def full_model(cfg):
    return AngularSpectrum(SimpleNamespace(nx=cfg["n"], ny=cfg["n"], lambdas=cfg["wavelength_metres"]),
                           cfg["distance_metres"], cfg["pitch_metres"], cfg["pitch_metres"],
                           pad_factor=cfg["pad_factor"])
