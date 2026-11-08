"""Execute a padded tiled shifted ASM through its finite tile-pair kernels.

The requested FFT size still defines every shifted transfer and band-limit
mask. Only impulse-response samples that can connect two tile pixels are
retained for execution. This is a factorization of that discrete operator,
not a replacement by a full-ASM kernel or a smaller transfer-frequency grid.
"""
from __future__ import annotations

import torch
from torch import nn

from optics.shifted_asm import (
    TiledShiftedAngularSpectrum,
    shifted_asm_transfer_function,
)


class CompactTiledShiftedAngularSpectrum(nn.Module):
    """Preserve the requested padded operator with a 2*tile execution FFT.

    For a tile of width T, output-input index differences lie in
    [-(T-1), T-1]. Embedding those samples of IFFT(H) in a 2T grid reproduces
    the central tile output, up to FFT roundoff. The transfer construction
    uses pad_factor*T samples, including its own mask and Nyquist rule.
    Initialization deduplicates equal shifts; the inherited execution keeps
    the existing all-input coherent summation and autograd behavior.

    Timings of this class are not timings of repeated pad_factor*T FFTs.
    The original implementation remains available for equivalence checks.
    """

    def __init__(
        self, field_size: int, tile_size: int, wavelength: float, z: float,
        pitch: float, pad_factor: int = 2, bandlimit: bool = True, *,
        mask_type: str = "hard", boundary_weight: float = 0.5,
        mask_delta_pixels: float = 16.0, nyquist_average: bool = False,
        device: torch.device | str | None = None,
    ):
        super().__init__()
        if not isinstance(pad_factor, int) or pad_factor < 2:
            raise ValueError("compact propagation requires integer pad_factor >= 2")
        self.transfer_pad_factor = pad_factor
        self.transfer_fft_size = pad_factor * tile_size
        self.execution_fft_size = 2 * tile_size
        self.propagation = TiledShiftedAngularSpectrum(
            field_size, tile_size, wavelength, z, pitch, pad_factor=2,
            bandlimit=bandlimit, mask_type=mask_type,
            boundary_weight=boundary_weight, mask_delta_pixels=mask_delta_pixels,
            nyquist_average=nyquist_average,
        ).to(device=device)
        if pad_factor == 2:
            return
        t = tile_size
        delta = torch.arange(-(t-1), t, device=device)
        coordinates = [(r, c) for r in range(field_size//t)
                       for c in range(field_size//t)]
        cache = {}
        with torch.no_grad():
            for dr in range(1-field_size//t, field_size//t):
                for dc in range(1-field_size//t, field_size//t):
                    transfer = shifted_asm_transfer_function(
                        self.transfer_fft_size, wavelength=wavelength, z=z,
                        pitch=pitch, shift_x=dr*t*pitch, shift_y=dc*t*pitch,
                        dtype=torch.complex64, device=device,
                        bandlimit=bandlimit, mask_type=mask_type,
                        boundary_weight=boundary_weight,
                        mask_delta_pixels=mask_delta_pixels,
                        nyquist_average=nyquist_average,
                    )
                    impulse = torch.fft.ifft2(transfer)
                    kernel = torch.zeros((2*t, 2*t), dtype=transfer.dtype,
                                         device=transfer.device)
                    kernel[delta[:, None] % (2*t), delta[None, :] % (2*t)] = (
                        impulse[delta[:, None] % self.transfer_fft_size,
                                delta[None, :] % self.transfer_fft_size]
                    )
                    cache[dr, dc] = torch.fft.fft2(kernel)
            self.propagation.transfer_functions = torch.stack([
                torch.stack([cache[ro-ri, co-ci] for ri, ci in coordinates])
                for ro, co in coordinates
            ])

    def forward(self, field: torch.Tensor) -> torch.Tensor:
        return self.propagation(field)
