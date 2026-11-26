"""Numerical validation for inverseAwithtile_out_of_core.py."""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from archive.optics.tiled_inverse import OutOfCoreInverseConfig as Config

PITCH = 10e-6
WAVELENGTH = 633e-9
Z = 0.03
PAD_FACTOR = 2
BANDLIMIT = True
LR = 0.05
BETA1 = 0.9
BETA2 = 0.999
EPS = 1e-8
TARGET_IMAGE_PATH = PROJECT_ROOT / "data" / "targets" / "pepper.tiff"
from optics.image_utils import load_target_intensity
from archive.optics.out_of_core_adam import adam_update
from optics.shifted_asm import TiledShiftedAngularSpectrum
from archive.optics.tiled_inverse import backward_pass, forward_pass
from archive.utils.direct_npy import DirectNpy2D
from archive.utils.streaming_image import initialize_state


def errors(actual: np.ndarray, expected: np.ndarray) -> dict[str, float]:
    difference = np.asarray(actual, dtype=np.float64) - np.asarray(
        expected, dtype=np.float64
    )
    denominator = max(float(np.linalg.norm(expected)), 1e-24)
    return {
        "relative_l2_error": float(np.linalg.norm(difference) / denominator),
        "maximum_absolute_error": float(np.max(np.abs(difference))),
    }


def write_full(path: Path, value: np.ndarray) -> None:
    store = DirectNpy2D(path)
    try:
        store.write_tile(0, 0, value)
        store.flush()
    finally:
        store.close()


def autograd_step(
    propagation: TiledShiftedAngularSpectrum,
    phase: torch.nn.Parameter,
    log_amplitude: torch.nn.Parameter,
    target: torch.Tensor,
    optimizer: torch.optim.Adam,
) -> tuple[float, np.ndarray]:
    optimizer.zero_grad()
    field = torch.exp(log_amplitude) * torch.exp(1j * phase)
    output = propagation(field)
    loss = torch.mean((output.abs().square() - target).square())
    loss.backward()
    reconstructed = output.detach().abs().square().cpu().numpy()
    optimizer.step()
    return float(loss.item()), reconstructed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=64)
    parser.add_argument("--tile-size", type=int, default=16)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.manual_seed(1234)
    initial_phase = (
        2 * torch.pi * torch.rand((args.n, args.n), dtype=torch.float32)
    )
    target = load_target_intensity(
        TARGET_IMAGE_PATH,
        args.n,
        "cpu",
        channel="red",
        normalization=None,
    )
    config = Config(
        device="cpu",
        n=args.n,
        tile_size=args.tile_size,
        pitch=PITCH,
        wavelength=WAVELENGTH,
        z=Z,
        pad_factor=PAD_FACTOR,
        bandlimit=BANDLIMIT,
        num_iters=args.steps,
        lr=LR,
        beta1=BETA1,
        beta2=BETA2,
        eps=EPS,
        output_mode="direct",
        warmup=0,
        seed=0,
        preview_max_size=64,
        target_path=TARGET_IMAGE_PATH,
        output_dir=Path("."),
    )
    propagation = TiledShiftedAngularSpectrum(
        field_size=args.n,
        tile_size=args.tile_size,
        wavelength=config.wavelength,
        z=config.z,
        pitch=config.pitch,
        pad_factor=config.pad_factor,
        bandlimit=config.bandlimit,
    )

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        paths = initialize_state(config, root / "work")
        write_full(paths["phase"], initial_phase.numpy())
        write_full(paths["target"], target.numpy())

        phase = initial_phase.clone().requires_grad_(True)
        log_amplitude = torch.tensor(0.0, requires_grad=True)
        output = propagation(torch.exp(log_amplitude) * torch.exp(1j*phase))
        loss = torch.mean((output.abs().square()-target).square())
        loss.backward()
        expected_phase_gradient = phase.grad.detach().numpy().copy()
        expected_log_gradient = float(log_amplitude.grad.item())

        manual_loss, _ = forward_pass(config, paths, 1.0)
        manual_log_gradient, _ = backward_pass(config, paths, 1.0)
        manual_phase_gradient = np.load(
            paths["phase_grad"], allow_pickle=False
        )
        gradient_results = {
            "loss_absolute_error": abs(manual_loss-float(loss.item())),
            "phase": errors(
                manual_phase_gradient, expected_phase_gradient
            ),
            "log_amplitude": {
                "absolute_error": abs(
                    manual_log_gradient-expected_log_gradient
                ),
                "relative_error": abs(
                    manual_log_gradient-expected_log_gradient
                ) / max(abs(expected_log_gradient), 1e-24),
            },
        }

        reference_phase = torch.nn.Parameter(initial_phase.clone())
        reference_log = torch.nn.Parameter(torch.tensor(0.0))
        reference_optimizer = torch.optim.Adam(
            [reference_phase, reference_log], lr=config.lr
        )
        reference_optimizer.zero_grad()
        reference_phase.grad = torch.from_numpy(
            expected_phase_gradient.copy()
        )
        reference_log.grad = torch.tensor(expected_log_gradient)
        reference_optimizer.step()
        # Requirement C compares the optimizers from exactly the same
        # gradients, independently of the preceding adjoint error check.
        write_full(paths["phase_grad"], expected_phase_gradient)
        updated_log, updated_m, updated_v, _ = adam_update(
            config,
            paths,
            1,
            0.0,
            0.0,
            0.0,
            expected_log_gradient,
        )
        updated_phase = np.load(paths["phase"], allow_pickle=False)
        adam_results = {
            "phase": errors(
                updated_phase, reference_phase.detach().numpy()
            ),
            "log_amplitude_absolute_error": abs(
                updated_log-float(reference_log.item())
            ),
            "manual_scalar_m": updated_m,
            "manual_scalar_v": updated_v,
        }

        # Reset and compare several complete optimization steps.
        paths = initialize_state(config, root / "multistep")
        write_full(paths["phase"], initial_phase.numpy())
        write_full(paths["target"], target.numpy())
        reference_phase = torch.nn.Parameter(initial_phase.clone())
        reference_log = torch.nn.Parameter(torch.tensor(0.0))
        reference_optimizer = torch.optim.Adam(
            [reference_phase, reference_log], lr=config.lr
        )
        manual_log = manual_m = manual_v = 0.0
        manual_losses = []
        reference_losses = []
        reference_reconstruction = None
        for step in range(1, args.steps+1):
            reference_loss, reference_reconstruction = autograd_step(
                propagation,
                reference_phase,
                reference_log,
                target,
                reference_optimizer,
            )
            amplitude = math.exp(manual_log)
            manual_loss, _ = forward_pass(config, paths, amplitude)
            manual_gradient, _ = backward_pass(
                config, paths, amplitude
            )
            manual_log, manual_m, manual_v, _ = adam_update(
                config,
                paths,
                step,
                manual_log,
                manual_m,
                manual_v,
                manual_gradient,
            )
            manual_losses.append(manual_loss)
            reference_losses.append(reference_loss)
        final_reconstruction_path = root / "manual_reconstruction.npy"
        forward_pass(
            config,
            paths,
            math.exp(manual_log),
            final_reconstruction_path,
        )
        manual_phase = np.load(paths["phase"], allow_pickle=False)
        manual_reconstruction = np.load(
            final_reconstruction_path, allow_pickle=False
        )
        with torch.no_grad():
            reference_reconstruction = propagation(
                torch.exp(reference_log) * torch.exp(1j*reference_phase)
            ).abs().square().numpy()
        multistep_results = {
            "steps": args.steps,
            "loss_history": errors(
                np.asarray(manual_losses), np.asarray(reference_losses)
            ),
            "phase": errors(
                manual_phase, reference_phase.detach().numpy()
            ),
            "log_amplitude_absolute_error": abs(
                manual_log-float(reference_log.item())
            ),
            "reconstruction": errors(
                manual_reconstruction, reference_reconstruction
            ),
        }

    results = {
        "configuration": {
            "n": args.n,
            "tile_size": args.tile_size,
            "steps": args.steps,
            "pad_factor": config.pad_factor,
            "bandlimit": config.bandlimit,
        },
        "autograd_gradient_comparison": gradient_results,
        "one_step_adam_comparison": adam_results,
        "multistep_comparison": multistep_results,
    }
    text = json.dumps(results, indent=2, ensure_ascii=False)
    print(text)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
