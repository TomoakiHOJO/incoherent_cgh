import math

import torch
import torch.nn as nn
from torch.autograd.function import once_differentiable

from optics._tile_adjoint_fft import TileAdjointFFT, propagate_inplace


# 角スペクトル法
class AngularSpectrum(nn.Module):

    def __init__(self, cfg, z, pitch_x, pitch_y, pad_factor=2, *,
                 transfer_phase_dtype=None):
        super().__init__()
        self.cfg = cfg
        self.z = float(z)
        self.pitch_x = pitch_x
        self.pitch_y = pitch_y
        self.pad_factor = pad_factor
        if transfer_phase_dtype not in (None, torch.float32, torch.float64):
            raise ValueError("transfer_phase_dtype must be float32 or float64")
        self.transfer_phase_dtype = transfer_phase_dtype

        # 伝達関数は学習対象ではないため、buffer として保持する。
        # model.to(device) を呼ぶと伝達関数も同じ device に移動する。
        otf = self._make_otf()
        self.register_buffer("otf", otf)

    def _make_otf(self):
        # 各軸の空間周波数 [1/m]
        fx = torch.fft.fftfreq(self.cfg.nx * self.pad_factor, d=self.pitch_x,
                               dtype=self.transfer_phase_dtype)
        fy = torch.fft.fftfreq(self.cfg.ny * self.pad_factor, d=self.pitch_y,
                               dtype=self.transfer_phase_dtype)

        FX, FY = torch.meshgrid(fx, fy, indexing='ij')

        # z 方向の空間周波数 kz = sqrt((1/lambda)^2 - fx^2 - fy^2)
        k = 1.0 / self.cfg.lambdas
        term = k**2 - FX**2 - FY**2

        # 今回は複素数の kz を扱わず、負値を 0 に丸める。
        term = torch.clamp(term, min=0.0)
        kz = torch.sqrt(term)  # (Nx, Ny)

        # 伝達関数 H(fx, fy)。形状は kz と同じ (Nx, Ny)。
        return torch.exp(1j * 2 * torch.pi * self.z * kz)

    def forward(self, field):
        """2次元の複素振幅 field を距離 z だけ伝搬させる。"""
        expected_shape = (self.cfg.nx, self.cfg.ny)
        if tuple(field.shape[-2:]) != expected_shape:
            raise ValueError(
                f"field must have spatial shape {expected_shape}, "
                f"got {tuple(field.shape)}"
            )

        padded_nx = self.cfg.nx * self.pad_factor
        padded_ny = self.cfg.ny * self.pad_factor
        offset_x = (padded_nx - self.cfg.nx) // 2
        offset_y = (padded_ny - self.cfg.ny) // 2

        padded_field = field.new_zeros(
            (*field.shape[:-2], padded_nx, padded_ny)
        )
        padded_field[
            ...,
            offset_x:offset_x + self.cfg.nx,
            offset_y:offset_y + self.cfg.ny,
        ] = field

        spectrum = torch.fft.fft2(padded_field)
        propagated = torch.fft.ifft2(spectrum * self.otf)
        return propagated[
            ...,
            offset_x:offset_x + self.cfg.nx,
            offset_y:offset_y + self.cfg.ny,
        ]


class _InplaceAngularSpectrum(torch.autograd.Function):
    """First-order adjoint for a fixed transfer on a single 2D field."""

    @staticmethod
    def forward(ctx, field, transfer, fft):
        nx, ny = field.shape
        mx, my = transfer.shape
        start_x, start_y = (mx - nx) // 2, (my - ny) // 2
        window = (slice(start_x, start_x + nx), slice(start_y, start_y + ny))
        ctx.save_for_backward(transfer)
        ctx.window = window
        ctx.fft = fft
        return propagate_inplace(field, transfer, window, fft)

    @staticmethod
    @once_differentiable
    def backward(ctx, gradient):
        (transfer,) = ctx.saved_tensors
        field_gradient = propagate_inplace(gradient, transfer, ctx.window, ctx.fft, adjoint=True)
        return field_gradient, None, None


class MemoryEfficientAngularSpectrum(AngularSpectrum):
    """Opt-in full-window ASM with one explicit FFT buffer per pass.

    The same fixed transfer is used in both passes. The saved transfer is
    read-only and no padded fields or spectra are saved for backward.
    Supports first-order gradients of a single 2D complex field.
    """

    def __init__(self, cfg, z, pitch_x, pitch_y, pad_factor=2, *,
                 transfer_phase_dtype=None):
        if not isinstance(pad_factor, int) or pad_factor < 1:
            raise ValueError("pad_factor must be a positive integer")
        super().__init__(cfg, z, pitch_x, pitch_y, pad_factor,
                         transfer_phase_dtype=transfer_phase_dtype)
        self.fft = TileAdjointFFT()

    def _validate_field(self, field):
        expected = (self.cfg.nx, self.cfg.ny)
        if field.shape != expected:
            raise ValueError(f"expected one 2D field with shape {expected}")
        if field.dtype not in (torch.complex64, torch.complex128):
            raise TypeError("the field must use complex64 or complex128")
        if field.device != self.otf.device:
            raise ValueError("the field and transfer must use the same device")
        if self.otf.requires_grad or torch.promote_types(field.dtype, self.otf.dtype) != field.dtype:
            raise ValueError("the transfer must be fixed and must not promote the field dtype")

    @torch.no_grad()
    def propagate_manual(self, field, *, adjoint=False):
        """Apply the fixed propagation/adjoint without an autograd Function.

        This explicit numerical API always returns a detached field. The
        differentiable forward API remains available for other experiments.
        """
        self._validate_field(field)
        nx, ny = field.shape
        mx, my = self.otf.shape
        start_x, start_y = (mx-nx)//2, (my-ny)//2
        window = (slice(start_x, start_x+nx), slice(start_y, start_y+ny))
        return propagate_inplace(field, self.otf, window, self.fft, adjoint=adjoint)

    def forward(self, field):
        self._validate_field(field)
        return _InplaceAngularSpectrum.apply(field, self.otf, self.fft)


# フーリエ変換レンズ
class FourierPropagation(nn.Module):

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg

    def forward(self, field):
        """2次元の複素振幅 field をフーリエ変換する。"""
        expected_shape = (self.cfg.nx, self.cfg.ny)
        if field.ndim != 2 or tuple(field.shape) != expected_shape:
            raise ValueError(
                f"field must have shape {expected_shape}, got {tuple(field.shape)}"
            )

        field = torch.fft.ifftshift(field, dim=(-2,-1))
        out = torch.fft.fft2(field)
        out = torch.fft.fftshift(out, dim=(-2,-1))

        return out / math.sqrt(self.cfg.nx * self.cfg.ny)
