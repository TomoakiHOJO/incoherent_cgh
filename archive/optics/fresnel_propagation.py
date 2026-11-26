# archive/optics/fresnel_propagation.py

import math

import torch
import torch.nn as nn


# -----------------------------------------------------------------------------
# シングル FFT フレネル
# -----------------------------------------------------------------------------
class FresnelPropagation(nn.Module):
    """
    Single-FFT Fresnel propagation.

    入力面:
        sampling pitch = pitch_x, pitch_y

    出力面:
        pitch は Fresnel-FFT の関係から自動的に決まる

        pitch_out_x = lambda * |z| / (nx * pitch_x)
        pitch_out_y = lambda * |z| / (ny * pitch_y)

    注意:
        入力と出力の sampling pitch を自由に指定する方法ではない。
        それを可能にするのが ShiftedFresnelPropagation。
    """

    def __init__(self, cfg, z, pitch_x, pitch_y):
        super().__init__()

        self.cfg = cfg
        self.z = float(z)
        self.pitch_x = float(pitch_x)
        self.pitch_y = float(pitch_y)

        if self.z == 0:
            raise ValueError("z must be non-zero.")

        self.wavelength = float(cfg.lambdas)
        self.k = 2.0 * math.pi / self.wavelength

        # Fresnel FFT によって決まる出力側サンプリングピッチ
        self.pitch_out_x = (
            self.wavelength * abs(self.z)
            / (self.cfg.nx * self.pitch_x)
        )
        self.pitch_out_y = (
            self.wavelength * abs(self.z)
            / (self.cfg.ny * self.pitch_y)
        )

        phase_in, phase_out = self._make_phase_factors()

        self.register_buffer("phase_in", phase_in)
        self.register_buffer("phase_out", phase_out)

    def _make_phase_factors(self):

        # 入力面座標
        x_in = (
            torch.arange(self.cfg.nx, dtype=torch.float64)
            - self.cfg.nx // 2
        ) * self.pitch_x

        y_in = (
            torch.arange(self.cfg.ny, dtype=torch.float64)
            - self.cfg.ny // 2
        ) * self.pitch_y

        X_in, Y_in = torch.meshgrid(
            x_in,
            y_in,
            indexing="ij",
        )

        # 出力面座標
        x_out = (
            torch.arange(self.cfg.nx, dtype=torch.float64)
            - self.cfg.nx // 2
        ) * self.pitch_out_x

        y_out = (
            torch.arange(self.cfg.ny, dtype=torch.float64)
            - self.cfg.ny // 2
        ) * self.pitch_out_y

        X_out, Y_out = torch.meshgrid(
            x_out,
            y_out,
            indexing="ij",
        )

        # Fresnel の入力側二次位相
        phase_in = torch.exp(
            1j
            * self.k
            / (2.0 * self.z)
            * (X_in**2 + Y_in**2)
        )

        # 出力側二次位相
        phase_out = torch.exp(
            1j
            * self.k
            / (2.0 * self.z)
            * (X_out**2 + Y_out**2)
        )

        return phase_in, phase_out

    def forward(self, field):
        """
        field を距離 z だけ Fresnel 伝搬する。

        field:
            (..., nx, ny)

        return:
            (..., nx, ny)
        """

        expected_shape = (self.cfg.nx, self.cfg.ny)

        if tuple(field.shape[-2:]) != expected_shape:
            raise ValueError(
                f"field must have spatial shape {expected_shape}, "
                f"got {tuple(field.shape)}"
            )

        # 入力側 quadratic phase
        field_chirped = field * self.phase_in

        # 中心原点の FFT
        field_chirped = torch.fft.ifftshift(
            field_chirped,
            dim=(-2, -1),
        )

        spectrum = torch.fft.fft2(
            field_chirped,
            dim=(-2, -1),
        )

        spectrum = torch.fft.fftshift(
            spectrum,
            dim=(-2, -1),
        )

        # 積分を離散和へ変換する面積要素
        spectrum = spectrum * self.pitch_x * self.pitch_y

        coefficient = (
            torch.exp(
                torch.tensor(
                    1j * self.k * self.z,
                    dtype=field.dtype,
                    device=field.device,
                )
            )
            / (1j * self.wavelength * self.z)
        )

        return (
            coefficient
            * self.phase_out
            * spectrum
        )

# -----------------------------------------------------------------------------
# 畳み込みフレネル
# -----------------------------------------------------------------------------
class FresnelPropagationConvolution(nn.Module):

    def __init__(self, cfg, z, pitch_x, pitch_y):
        super().__init__()

        self.cfg = cfg
        self.z = float(z)
        self.pitch_x = pitch_x
        self.pitch_y = pitch_y

        otf = self._make_otf()
        self.register_buffer("otf", otf)

    def _make_otf(self):
        fx = torch.fft.fftfreq(
            self.cfg.nx,
            d=self.pitch_x,
        )

        fy = torch.fft.fftfreq(
            self.cfg.ny,
            d=self.pitch_y,
        )

        FX, FY = torch.meshgrid(
            fx,
            fy,
            indexing="ij",
        )

        wavelength = self.cfg.lambdas

        # 定数位相と周波数依存の位相を1つの Tensor として計算する。
        # torch.exp() に Python の complex 値を直接渡すと TypeError になる。
        phase = (
            2 * torch.pi / wavelength * self.z
            - torch.pi
            * wavelength
            * self.z
            * (FX**2 + FY**2)
        )

        return torch.exp(1j * phase)

    def forward(self, field):

        expected_shape = (
            self.cfg.nx,
            self.cfg.ny,
        )

        if tuple(field.shape[-2:]) != expected_shape:
            raise ValueError(
                f"field must have spatial shape {expected_shape}, "
                f"got {tuple(field.shape)}"
            )

        spectrum = torch.fft.fft2(field)

        return torch.fft.ifft2(
            spectrum * self.otf
        )
# -----------------------------------------------------------------------------
# シフトフレネル
# -----------------------------------------------------------------------------
class ShiftedFresnelPropagation(nn.Module):
    """
    Shifted Fresnel diffraction.

    Muffoletto et al.,
    "Shifted Fresnel diffraction for computational holography",
    Optics Express 15, 5631-5640 (2007).

    入力面と出力面について

        - sampling pitch を独立に指定可能
        - 面内の中心位置を独立に指定可能

    とする。

    center_in:
        入力配列中心の物理座標 [m]

    center_out:
        出力配列中心の物理座標 [m]

    例:
        center_in  = (0.0, 0.0)
        center_out = (2e-3, -1e-3)

    とすれば、出力面上の中心が
    (2 mm, -1 mm) の領域だけを計算する。
    """

    def __init__(
        self,
        cfg,
        z,
        pitch_in_x,
        pitch_in_y,
        pitch_out_x,
        pitch_out_y,
        center_in=(0.0, 0.0),
        center_out=(0.0, 0.0),
    ):
        super().__init__()

        self.cfg = cfg
        self.z = float(z)

        if self.z == 0:
            raise ValueError("z must be non-zero.")

        self.wavelength = float(cfg.lambdas)
        self.k = 2.0 * math.pi / self.wavelength

        self.pitch_in_x = float(pitch_in_x)
        self.pitch_in_y = float(pitch_in_y)

        self.pitch_out_x = float(pitch_out_x)
        self.pitch_out_y = float(pitch_out_y)

        self.center_in = (
            float(center_in[0]),
            float(center_in[1]),
        )

        self.center_out = (
            float(center_out[0]),
            float(center_out[1]),
        )

        # 論文の scaled DFT parameter
        #
        # s = Δx Δx' / (λ z)
        # t = Δy Δy' / (λ z)
        self.sx = (
            self.pitch_out_x
            * self.pitch_in_x
            / (self.wavelength * self.z)
        )

        self.sy = (
            self.pitch_out_y
            * self.pitch_in_y
            / (self.wavelength * self.z)
        )

        (
            phase_input,
            phase_output,
            chirp_input,
            chirp_kernel,
        ) = self._make_factors()

        self.register_buffer(
            "phase_input",
            phase_input,
        )

        self.register_buffer(
            "phase_output",
            phase_output,
        )

        self.register_buffer(
            "chirp_input",
            chirp_input,
        )

        self.register_buffer(
            "chirp_kernel",
            chirp_kernel,
        )

    def _make_factors(self):

        nx = self.cfg.nx
        ny = self.cfg.ny

        # ---------------------------------------------------------------------
        # 論文では
        #
        # x'_p = x'_0 + p Δx'
        # x_m  = x_0  + m Δx
        #
        # と「左端」を基準にしている。
        #
        # このコードでは API として center を指定し、
        # 内部で論文の x'_0, x_0 に変換する。
        # ---------------------------------------------------------------------

        x0_in = (
            self.center_in[0]
            - (nx - 1) * self.pitch_in_x / 2.0
        )

        y0_in = (
            self.center_in[1]
            - (ny - 1) * self.pitch_in_y / 2.0
        )

        x0_out = (
            self.center_out[0]
            - (nx - 1) * self.pitch_out_x / 2.0
        )

        y0_out = (
            self.center_out[1]
            - (ny - 1) * self.pitch_out_y / 2.0
        )

        p = torch.arange(nx, dtype=torch.float64)
        q = torch.arange(ny, dtype=torch.float64)

        m = torch.arange(nx, dtype=torch.float64)
        n = torch.arange(ny, dtype=torch.float64)

        P, Q = torch.meshgrid(p, q, indexing="ij")
        M, N = torch.meshgrid(m, n, indexing="ij")

        # 物理座標
        X_in = x0_in + P * self.pitch_in_x
        Y_in = y0_in + Q * self.pitch_in_y

        X_out = x0_out + M * self.pitch_out_x
        Y_out = y0_out + N * self.pitch_out_y

        # ---------------------------------------------------------------------
        # Eq. (13) の input 側
        #
        # exp[i π (x'^2 + y'^2)/(λ z)]
        #
        # ×
        #
        # exp[-i 2π (x' x0 + y' y0)/(λ z)]
        # ---------------------------------------------------------------------

        phase_input = torch.exp(
            1j
            * math.pi
            / (self.wavelength * self.z)
            * (X_in**2 + Y_in**2)
        )

        phase_input = phase_input * torch.exp(
            -1j
            * 2.0
            * math.pi
            / (self.wavelength * self.z)
            * (
                X_in * x0_out
                + Y_in * y0_out
            )
        )

        # ---------------------------------------------------------------------
        # Eq. (13) の output 側
        #
        # exp[i π (x_m^2 + y_n^2)/(λ z)]
        #
        # ×
        #
        # exp[-i 2π
        #      (x'_0 m Δx + y'_0 n Δy)/(λ z)]
        # ---------------------------------------------------------------------

        phase_output = torch.exp(
            1j
            * math.pi
            / (self.wavelength * self.z)
            * (X_out**2 + Y_out**2)
        )

        phase_output = phase_output * torch.exp(
            -1j
            * 2.0
            * math.pi
            / (self.wavelength * self.z)
            * (
                x0_in * M * self.pitch_out_x
                + y0_in * N * self.pitch_out_y
            )
        )

        # ---------------------------------------------------------------------
        # scaled DFT
        #
        # exp[-i 2π (sx p m + sy q n)]
        #
        # を Bluestein 型に変形する。
        #
        # exp[-i 2π s p m]
        #
        # =
        #
        # exp[-i π s p^2]
        # exp[-i π s m^2]
        # exp[+i π s (m-p)^2]
        # ---------------------------------------------------------------------

        chirp_input = torch.exp(
            -1j
            * math.pi
            * (
                self.sx * P**2
                + self.sy * Q**2
            )
        )

        # convolution 用 kernel
        #
        # 差 m-p は -(N-1) ... +(N-1)
        # を取るため、2N サイズに zero-padding して circular convolution
        # として計算する。
        lx = 2 * nx
        ly = 2 * ny

        dx_index = torch.arange(lx, dtype=torch.float64)
        dy_index = torch.arange(ly, dtype=torch.float64)

        # FFT 上で負インデックスになる部分を
        # 0, 1, ..., N-1, -N, ..., -1
        # と解釈する。
        dx_index = torch.where(
            dx_index < nx,
            dx_index,
            dx_index - lx,
        )

        dy_index = torch.where(
            dy_index < ny,
            dy_index,
            dy_index - ly,
        )

        DX, DY = torch.meshgrid(
            dx_index,
            dy_index,
            indexing="ij",
        )

        chirp_kernel = torch.exp(
            1j
            * math.pi
            * (
                self.sx * DX**2
                + self.sy * DY**2
            )
        )

        return (
            phase_input,
            phase_output,
            chirp_input,
            chirp_kernel,
        )

    def _scaled_dft(self, field):
        """
        2次元 scaled DFT

        H[m,n]
          =
        Σ_p Σ_q
        field[p,q]
        exp[-i 2π (sx p m + sy q n)]

        を chirp convolution で計算する。
        """

        nx = self.cfg.nx
        ny = self.cfg.ny

        lx = 2 * nx
        ly = 2 * ny

        # Eq. (16)
        a = field * self.chirp_input

        # zero padding
        a_pad = torch.zeros(
            (*a.shape[:-2], lx, ly),
            dtype=a.dtype,
            device=a.device,
        )

        a_pad[..., :nx, :ny] = a

        # convolution theorem
        A = torch.fft.fft2(
            a_pad,
            dim=(-2, -1),
        )

        B = torch.fft.fft2(
            self.chirp_kernel,
            dim=(-2, -1),
        )

        conv = torch.fft.ifft2(
            A * B,
            dim=(-2, -1),
        )

        # 必要な出力領域
        conv = conv[..., :nx, :ny]

        m = torch.arange(
            nx,
            dtype=torch.float64,
            device=field.device,
        )

        n = torch.arange(
            ny,
            dtype=torch.float64,
            device=field.device,
        )

        M, N = torch.meshgrid(
            m,
            n,
            indexing="ij",
        )

        # Eq. (15) の外側 chirp
        chirp_output = torch.exp(
            -1j
            * math.pi
            * (
                self.sx * M**2
                + self.sy * N**2
            )
        )

        return chirp_output * conv

    def forward(self, field):
        """
        Shifted Fresnel propagation.

        field:
            (..., nx, ny)

        return:
            (..., nx, ny)
        """

        expected_shape = (
            self.cfg.nx,
            self.cfg.ny,
        )

        if tuple(field.shape[-2:]) != expected_shape:
            raise ValueError(
                f"field must have spatial shape {expected_shape}, "
                f"got {tuple(field.shape)}"
            )

        # Fresnel input phase
        x = field * self.phase_input

        # scaled Fourier transform
        x = self._scaled_dft(x)

        # 積分の dx' dy'
        x = (
            x
            * self.pitch_in_x
            * self.pitch_in_y
        )

        coefficient = (
            torch.exp(
                torch.tensor(
                    1j * self.k * self.z,
                    dtype=field.dtype,
                    device=field.device,
                )
            )
            / (
                1j
                * self.wavelength
                * self.z
            )
        )

        return (
            coefficient
            * self.phase_output
            * x
        )
