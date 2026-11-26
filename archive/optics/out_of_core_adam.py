"""Direct-I/O Adam updates for a tiled phase and scalar log-amplitude."""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Protocol

import torch

from archive.utils.direct_npy import DirectNpy2D


class AdamConfig(Protocol):
    """Configuration attributes required by the out-of-core Adam step."""

    device: str
    n: int
    tile_size: int
    lr: float
    beta1: float
    beta2: float
    eps: float


def _tile_origins(config: AdamConfig):
    for row in range(0, config.n, config.tile_size):
        for column in range(0, config.n, config.tile_size):
            yield row, column


def adam_update(
    config: AdamConfig,
    paths: dict[str, Path],
    iteration: int,
    log_amplitude: float,
    log_amplitude_m: float,
    log_amplitude_v: float,
    log_amplitude_gradient: float,
) -> tuple[float, float, float, float]:
    """Apply PyTorch-compatible Adam to phase tiles and ``log_amplitude``."""
    started = time.perf_counter()
    phase_store = DirectNpy2D(paths["phase"])
    gradient_store = DirectNpy2D(paths["phase_grad"], "rb")
    m_store = DirectNpy2D(paths["phase_m"])
    v_store = DirectNpy2D(paths["phase_v"])
    bias1 = 1.0 - config.beta1**iteration
    bias2 = 1.0 - config.beta2**iteration
    try:
        with torch.no_grad():
            for row, column in _tile_origins(config):
                phase = torch.from_numpy(
                    phase_store.read_tile(
                        row, column, config.tile_size, config.tile_size
                    )
                ).to(config.device)
                gradient = torch.from_numpy(
                    gradient_store.read_tile(
                        row, column, config.tile_size, config.tile_size
                    )
                ).to(config.device)
                moment = torch.from_numpy(
                    m_store.read_tile(
                        row, column, config.tile_size, config.tile_size
                    )
                ).to(config.device)
                variance = torch.from_numpy(
                    v_store.read_tile(
                        row, column, config.tile_size, config.tile_size
                    )
                ).to(config.device)
                moment.mul_(config.beta1).add_(gradient, alpha=1-config.beta1)
                variance.mul_(config.beta2).addcmul_(
                    gradient, gradient, value=1-config.beta2
                )
                denominator = variance.sqrt() / math.sqrt(bias2)
                denominator.add_(config.eps)
                phase.addcdiv_(
                    moment,
                    denominator,
                    value=-config.lr / bias1,
                )
                phase_store.write_tile(row, column, phase.cpu().numpy())
                m_store.write_tile(row, column, moment.cpu().numpy())
                v_store.write_tile(row, column, variance.cpu().numpy())
        phase_store.flush()
        m_store.flush()
        v_store.flush()
    finally:
        phase_store.close()
        gradient_store.close()
        m_store.close()
        v_store.close()

    scalar = torch.tensor(log_amplitude, dtype=torch.float32)
    scalar_m = torch.tensor(log_amplitude_m, dtype=torch.float32)
    scalar_v = torch.tensor(log_amplitude_v, dtype=torch.float32)
    scalar_grad = torch.tensor(log_amplitude_gradient, dtype=torch.float32)
    scalar_m.mul_(config.beta1).add_(scalar_grad, alpha=1-config.beta1)
    scalar_v.mul_(config.beta2).addcmul_(
        scalar_grad, scalar_grad, value=1-config.beta2
    )
    denominator = scalar_v.sqrt() / math.sqrt(bias2)
    denominator.add_(config.eps)
    scalar.addcdiv_(scalar_m, denominator, value=-config.lr / bias1)
    return (
        float(scalar.item()),
        float(scalar_m.item()),
        float(scalar_v.item()),
        time.perf_counter() - started,
    )
