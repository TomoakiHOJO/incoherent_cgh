import math

import torch
import torch.nn as nn


# 角スペクトル法
class AngularSpectrum(nn.Module):

    def __init__(self, cfg, z, pitch_x, pitch_y, pad_factor=2):
        super().__init__()
        self.cfg = cfg
        self.z = float(z)
        self.pitch_x = pitch_x
        self.pitch_y = pitch_y
        self.pad_factor = pad_factor

        # 伝達関数は学習対象ではないため、buffer として保持する。
        # model.to(device) を呼ぶと伝達関数も同じ device に移動する。
        otf = self._make_otf()
        self.register_buffer("otf", otf)

    def _make_otf(self):
        # 各軸の空間周波数 [1/m]
        fx = torch.fft.fftfreq(self.cfg.nx * self.pad_factor, d=self.pitch_x)
        fy = torch.fft.fftfreq(self.cfg.ny * self.pad_factor, d=self.pitch_y)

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
