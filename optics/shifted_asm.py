"""Shifted band-limited angular spectrum propagation between parallel offset windows.

Coordinates: array axis 0 = x, axis 1 = y; shifts are output centre minus
input centre in metres. Input tile is zero-padded to an FFT work grid; the
central tile of its inverse FFT is the requested output window.

The band limit follows Matsushima (2010), the sampled transfer-phase slope
criterion in both frequency axes. Note that this restriction deliberately
loses spectral information in strongly off-axis or long-distance cases.
"""
from __future__ import annotations

import math
from numbers import Real
import torch
import torch.nn as nn


def validate_shifted_asm_mask_options(
    mask_type: str = "hard",
    boundary_weight: float = 0.5,
    mask_delta_pixels: float = 16.0,
    *,
    nyquist_average: bool = False,
) -> None:
    """Validate mask selection without creating a frequency grid.

    ``boundary_weight`` applies to each axis of the hard mask. The soft
    and inward widths are expressed in phase-gradient/pitch units, not FFT
    frequency bins. Width is ignored by the hard mask.
    """
    if mask_type not in ("hard", "soft", "inward"):
        raise ValueError("mask_type must be 'hard', 'soft', or 'inward'")
    if not isinstance(nyquist_average, bool):
        raise ValueError("nyquist_average must be a bool")
    if not isinstance(boundary_weight, Real) or boundary_weight not in (0, 0.5, 1):
        raise ValueError("boundary_weight must be 0, 0.5, or 1")
    if mask_type != "hard" and (
        not isinstance(mask_delta_pixels, Real)
        or not math.isfinite(mask_delta_pixels)
        or mask_delta_pixels <= 0
    ):
        raise ValueError("mask_delta_pixels must be finite and > 0")


def shifted_asm_frequency_grid(
    fft_size: int,
    pitch: float,
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the unshifted frequency grid, with axes fx and fy respectively."""
    if not isinstance(fft_size, int) or fft_size < 1:
        raise ValueError("fft_size must be an integer >= 1")
    if pitch <= 0:
        raise ValueError("pitch must be positive")

    frequency = torch.fft.fftfreq(
        fft_size,
        d=pitch,
        device=device,
        dtype=dtype,
    )
    return torch.meshgrid(frequency, frequency, indexing="ij")


def shifted_asm_bandlimit_mask(
    FX: torch.Tensor,
    FY: torch.Tensor,
    *,
    wavelength: float,
    z: float,
    pitch: float,
    shift_x: float,
    shift_y: float,
    mask_type: str = "hard",
    boundary_weight: float = 0.5,
    mask_delta_pixels: float = 16.0,
    nyquist_average: bool = False,
    _reuse_workspace: bool = False,
    _integer_shifts_validated: bool = False,
) -> torch.Tensor:
    """Return phase-gradient band-limit amplitude weights.

    ``FX`` and ``FY`` must be the unshifted grids returned by
    :func:`shifted_asm_frequency_grid`. Let S be half the FFT period and
    delta = ``mask_delta_pixels * pitch``. Each axis uses:

    * ``hard``: 1 for |g| < S, ``boundary_weight`` exactly at S, 0 outside.
      The default 0.5 preserves the existing half-endpoint convention.
      Choosing 0 or 1 reproduces strict exclusion or inclusive endpoints.
    * ``soft``: 1 up to S-delta, 1/2 at S, 0 from S+delta, with a centered
      raised-cosine transition. This relaxes the original outer band limit.
    * ``inward``: 1 up to S-2*delta, 0 from S, with a raised-cosine
      transition wholly inside the original band. Boundary DC is excluded.

    The two amplitude weights are multiplied, including the propagating-
    wave condition, and returned as float32. Thus a hard corner receives
    ``boundary_weight**2``. Soft/inward ignore ``boundary_weight``. Delta
    is a half width in phase-gradient/pitch units, not frequency bins.
    Very wide transitions can reach g=0 (soft: delta>S; inward: 2delta>S)
    and attenuate even the center. No geometric rectangle approximation
    or input/output brightness normalization is performed.

    ``nyquist_average=True`` additionally averages the positive/negative
    Nyquist endpoint evaluations on an even FFT grid. The crossing averages
    all four sign combinations. Interior samples and DC are unchanged. This
    opt-in rule requires integer-pixel shifts, for which the transfer phase
    agrees at equivalent endpoints. Odd FFT grids have no Nyquist bin and
    are unchanged. False (the default) retains the original arithmetic.
    ``_integer_shifts_validated`` is an internal vectorization hook: callers
    must first guarantee integer-pixel shifts, e.g. an integer tile lattice.
    """
    if FX.ndim != 2 or FX.shape != FY.shape or FX.shape[0] != FX.shape[1]:
        raise ValueError("FX and FY must be square 2D tensors of equal shape")
    if wavelength <= 0 or pitch <= 0 or z <= 0:
        raise ValueError("wavelength, pitch, z must be positive")
    validate_shifted_asm_mask_options(
        mask_type, boundary_weight, mask_delta_pixels,
        nyquist_average=nyquist_average,
    )
    if nyquist_average and FX.shape[0] % 2 == 0 and not _integer_shifts_validated:
        for shift in (shift_x, shift_y):
            pixels = shift / pitch
            if not math.isfinite(pixels) or not math.isclose(
                pixels, round(pixels), rel_tol=0, abs_tol=1e-9
            ):
                raise ValueError(
                    "nyquist_average requires integer-pixel shifts"
                )

    # Meshgrid inputs are broadcast views. Form the radicand from the
    # frequency vectors so squaring does not allocate two full planes.
    if _reuse_workspace:
        if mask_type != "soft" or FX.dtype != torch.float32 or FY.dtype != torch.float32:
            raise ValueError("workspace reuse requires a float32 soft mask")
        radicand = wavelength**(-2) - FX[:, :1].square()
        safe_fz = radicand - FY[:1, :].square()
        propagating = safe_fz > 0
        safe_fz.clamp_min_(0).sqrt_()
        # Preserve the reference value of 1 at nonpropagating frequencies.
        safe_fz.masked_fill_(~propagating, 1)
    else:
        radicand = wavelength**(-2) - FX.square() - FY.square()
        propagating = radicand > 0
        fz = torch.sqrt(torch.clamp(radicand, min=0))
        safe_fz = torch.where(propagating, fz, torch.ones_like(fz))
        del radicand, fz

    half_period = FX.shape[0] * pitch / 2
    def axis_weight(gradient: torch.Tensor) -> torch.Tensor:
        radius = gradient.abs()
        if mask_type == "hard":
            return (
                (radius < half_period).to(torch.float32)
                + boundary_weight * (radius == half_period).to(torch.float32)
            )
        delta = mask_delta_pixels * pitch
        if mask_type == "soft":
            coordinate = ((radius - half_period) / delta).clamp(-1, 1)
            return (0.5 * (1 - torch.sin(math.pi * coordinate / 2))).float()
        coordinate = (
            (radius - (half_period - 2 * delta)) / (2 * delta)
        ).clamp(0, 1)
        return (0.5 * (1 + torch.cos(math.pi * coordinate))).float()

    if _reuse_workspace:
        def soft_weight_(gradient):
            gradient.abs_().sub_(half_period).div_(mask_delta_pixels * pitch)
            gradient.clamp_(-1, 1).mul_(math.pi).div_(2).sin_()
            return gradient.neg_().add_(1).mul_(0.5)

        # The x buffer becomes the result, and the y buffer is temporary.
        weight_x = torch.empty_like(safe_fz)
        torch.mul(FX, z, out=weight_x)
        weight_x.div_(safe_fz).neg_().add_(shift_x)
        soft_weight_(weight_x)

        weight_y = torch.empty_like(safe_fz)
        torch.mul(FY, z, out=weight_y)
        weight_y.div_(safe_fz).neg_().add_(shift_y)
        soft_weight_(weight_y)
        mask = weight_x
        if not nyquist_average or FX.shape[0] % 2:
            return mask.mul_(propagating).mul_(weight_y)
    else:
        weight_x = axis_weight(shift_x - z * FX / safe_fz)
        weight_y = axis_weight(shift_y - z * FY / safe_fz)
        mask = propagating * weight_x * weight_y
        if not nyquist_average or FX.shape[0] % 2:
            return mask

    # Sign flips leave fz and the propagating condition unchanged. Evaluate
    # only the affected row/column, not four full work grids. Keep the
    # four-term corner sum in the same order as the research implementation.
    index = FX.shape[0] // 2
    positive_x = axis_weight(
        shift_x + z * FX[index, :] / safe_fz[index, :]
    )
    positive_y = axis_weight(
        shift_y + z * FY[:, index] / safe_fz[:, index]
    )
    row_other = propagating[index, :] * positive_x * weight_y[index, :]
    column_other = propagating[:, index] * weight_x[:, index] * positive_y
    corner_other = propagating[index, index] * positive_x[index] * positive_y[index]
    averaged = mask.mul_(propagating).mul_(weight_y) if _reuse_workspace else mask.clone()
    corner = (mask[index, index] + row_other[index] + column_other[index] + corner_other) / 4
    averaged[index, :] = (mask[index, :] + row_other) / 2
    averaged[:, index] = (mask[:, index] + column_other) / 2
    averaged[index, index] = corner
    return averaged


def center_pad_shifted_asm_tile(
    tile: torch.Tensor,
    pad_factor: int = 2,
) -> tuple[torch.Tensor, int]:
    """Center a square tile in the same FFT work grid used by shifted ASM."""
    if tile.ndim != 2 or tile.shape[0] != tile.shape[1]:
        raise ValueError("tile must be a square 2D tensor")
    if not isinstance(pad_factor, int) or pad_factor < 1:
        raise ValueError("pad_factor must be an integer >= 1")

    n = tile.shape[0]
    fft_size = pad_factor * n
    offset = (fft_size - n) // 2
    padded = torch.zeros(
        (fft_size, fft_size),
        dtype=tile.dtype,
        device=tile.device,
    )
    padded[offset:offset + n, offset:offset + n] = tile
    return padded, offset


def shifted_asm_transfer_function(
    fft_size: int, *, wavelength: float, z: float, pitch: float,
    shift_x: float, shift_y: float, dtype: torch.dtype,
    device: torch.device | str | None = None, bandlimit: bool = True,
    mask_type: str = "hard", boundary_weight: float = 0.5,
    mask_delta_pixels: float = 16.0, nyquist_average: bool = False,
) -> torch.Tensor:
    """Build the field-independent transfer used by tile and patch propagation."""
    if wavelength <= 0 or pitch <= 0 or z <= 0:
        raise ValueError("wavelength, pitch, z must be positive")
    FX, FY = shifted_asm_frequency_grid(fft_size, pitch, device=device)
    radicand = wavelength**(-2) - FX.square() - FY.square()
    propagating = radicand > 0
    fz = torch.sqrt(torch.clamp(radicand, min=0))
    # Keep the large propagation phase in float64 until the field-dtype cast.
    phase = 2 * math.pi * (z * fz + shift_x * FX + shift_y * FY)
    h = torch.exp(1j * phase).to(dtype)
    if bandlimit:
        del radicand, propagating, fz, phase
        mask = shifted_asm_bandlimit_mask(
            FX,
            FY,
            wavelength=wavelength,
            z=z,
            pitch=pitch,
            shift_x=shift_x,
            shift_y=shift_y,
            mask_type=mask_type,
            boundary_weight=boundary_weight,
            mask_delta_pixels=mask_delta_pixels,
            nyquist_average=nyquist_average,
        )
        h = h * mask
    else:
        h = h * propagating
    return h


class ShiftedASMBaseTransfer:
    """Reuse the unshifted, unmasked transfer and form each shift on demand."""

    def __init__(self, *, mask_dtype: torch.dtype = torch.float64,
                 phase_dtype: torch.dtype = torch.float64) -> None:
        if mask_dtype not in (torch.float32, torch.float64):
            raise ValueError("mask_dtype must be float32 or float64")
        if phase_dtype not in (torch.float32, torch.float64):
            raise ValueError("phase_dtype must be float32 or float64")
        self.mask_dtype = mask_dtype
        self.phase_dtype = phase_dtype
        self._key = None
        self._base = None
        self._frequency = None

    def transfer(
        self, fft_size: int, *, wavelength: float, z: float, pitch: float,
        shift_x: float, shift_y: float, dtype: torch.dtype, device: torch.device,
        mask_type: str, boundary_weight: float, mask_delta_pixels: float,
        nyquist_average: bool,
    ) -> torch.Tensor:
        key = (fft_size, wavelength, z, pitch, dtype, device)
        with torch.inference_mode(False), torch.no_grad():
            if key != self._key:
                self._key = None
                self._base = None
                fx, fy = shifted_asm_frequency_grid(fft_size, pitch, device=device,
                                                     dtype=self.phase_dtype)
                radicand = wavelength**(-2) - fx.square() - fy.square()
                fz = torch.sqrt(torch.clamp(radicand, min=0))
                phase = ((2 * math.pi * z) * fz if self.phase_dtype == torch.float32
                         else 2 * math.pi * (z * fz))
                self._base = torch.exp(1j * phase).to(dtype)
                self._frequency = fx[:, 0]
                self._key = key
                del radicand, fz, phase
            frequency = self._frequency
            mask_frequency = frequency.to(self.mask_dtype)
            fx, fy = torch.meshgrid(mask_frequency, mask_frequency, indexing="ij")
            mask = shifted_asm_bandlimit_mask(
                fx, fy, wavelength=wavelength, z=z, pitch=pitch,
                shift_x=shift_x, shift_y=shift_y, mask_type=mask_type,
                boundary_weight=boundary_weight, mask_delta_pixels=mask_delta_pixels,
                nyquist_average=nyquist_average,
                _reuse_workspace=self.mask_dtype == torch.float32 and mask_type == "soft",
            )
            ramp_x = torch.exp(1j * (2 * math.pi * (shift_x * frequency))).to(dtype)
            ramp_y = torch.exp(1j * (2 * math.pi * (shift_y * frequency))).to(dtype)
            transfer = self._base * ramp_x[:, None]
            transfer.mul_(ramp_y[None, :])
            return transfer.mul_(mask)


def shifted_asm_tile(
    tile: torch.Tensor,
    *,
    wavelength: float,
    z: float,
    pitch: float,
    shift_x: float,
    shift_y: float,
    pad_factor: int = 2,
    bandlimit: bool = True,
    mask_type: str = "hard", #----------ここで色々変更可能-----------
    boundary_weight: float = 0.5,
    mask_delta_pixels: float = 16.0,
    nyquist_average: bool = False,
) -> torch.Tensor:
    """Propagate one square complex input tile to a displaced same-sized tile.

    Zero padding is *internal* (FFT length pad_factor * tile_size), not full-
    image padding; it reduces circular wrap, but does not guarantee its absence.
    Mask options follow :func:`shifted_asm_bandlimit_mask` and are ignored
    when ``bandlimit=False``.
    """
    if not torch.is_complex(tile):
        raise TypeError("tile must be complex")
    if wavelength <= 0 or pitch <= 0 or z <= 0:
        raise ValueError("wavelength, pitch, z must be positive")
    if tile.ndim != 2 or tile.shape[0] != tile.shape[1]:
        raise ValueError("tile must be a square 2D tensor")
    if not isinstance(pad_factor, int) or pad_factor < 1:
        raise ValueError("pad_factor must be an integer >= 1")
    n = tile.shape[0]
    h = shifted_asm_transfer_function(
        n * pad_factor, wavelength=wavelength, z=z, pitch=pitch, shift_x=shift_x,
        shift_y=shift_y, dtype=tile.dtype, device=tile.device,
        bandlimit=bandlimit, mask_type=mask_type, boundary_weight=boundary_weight,
        mask_delta_pixels=mask_delta_pixels, nyquist_average=nyquist_average,
    )
    padded, offset = center_pad_shifted_asm_tile(tile, pad_factor)
    propagated = torch.fft.ifft2(torch.fft.fft2(padded) * h)
    return propagated[offset:offset+n, offset:offset+n]


def tiled_shifted_asm(
    field: torch.Tensor,
    *,
    tile_size: int,
    wavelength: float,
    z: float,
    pitch: float,
    pad_factor: int = 2,
    bandlimit: bool = True,
    mask_type: str = "hard",
    boundary_weight: float = 0.5,
    mask_delta_pixels: float = 16.0,
    nyquist_average: bool = False,
) -> torch.Tensor:
    """Propagate a square field by summing every shifted tile contribution.

    The input and output planes use the same square tiling.  For each output
    tile, contributions from all input tiles are propagated with
    :func:`shifted_asm_tile` and coherently summed.  The assembly uses only
    differentiable PyTorch operations, so gradients flow back to ``field``.
    """
    if field.ndim != 2 or field.shape[0] != field.shape[1]:
        raise ValueError("field must be a square 2D tensor")
    if not torch.is_complex(field):
        raise TypeError("field must be complex")
    if not isinstance(tile_size, int) or tile_size < 1:
        raise ValueError("tile_size must be an integer >= 1")

    field_size = field.shape[0]
    if field_size % tile_size != 0:
        raise ValueError("field size must be divisible by tile_size")

    tiles_per_axis = field_size // tile_size
    input_tiles = [
        (
            row,
            column,
            field[
                row * tile_size:(row + 1) * tile_size,
                column * tile_size:(column + 1) * tile_size,
            ],
        )
        for row in range(tiles_per_axis)
        for column in range(tiles_per_axis)
    ]

    output_tiles = []
    for output_row in range(tiles_per_axis):
        for output_column in range(tiles_per_axis):
            contributions = []
            for input_row, input_column, input_tile in input_tiles:
                contributions.append(
                    shifted_asm_tile(
                        input_tile,
                        wavelength=wavelength,
                        z=z,
                        pitch=pitch,
                        shift_x=(output_row - input_row) * tile_size * pitch,
                        shift_y=(output_column - input_column)
                        * tile_size
                        * pitch,
                        pad_factor=pad_factor,
                        bandlimit=bandlimit,
                        mask_type=mask_type,
                        boundary_weight=boundary_weight,
                        mask_delta_pixels=mask_delta_pixels,
                        nyquist_average=nyquist_average,
                    )
                )
            output_tiles.append(torch.stack(contributions).sum(dim=0))

    tiled = torch.stack(output_tiles).reshape(
        tiles_per_axis,
        tiles_per_axis,
        tile_size,
        tile_size,
    )
    return tiled.permute(0, 2, 1, 3).reshape(field_size, field_size)


class TiledShiftedAngularSpectrum(nn.Module):
    """Differentiable all-to-all tiled shifted-ASM propagator.

    Unlike :func:`tiled_shifted_asm`, this module precomputes every transfer
    function.  Reuse one instance during iterative optimization.
    """

    def __init__(
        self,
        field_size: int,
        tile_size: int,
        wavelength: float,
        z: float,
        pitch: float,
        pad_factor: int = 2,
        bandlimit: bool = True,
        *,
        mask_type: str = "hard",
        boundary_weight: float = 0.5,
        mask_delta_pixels: float = 16.0,
        nyquist_average: bool = False,
    ):
        super().__init__()
        if not isinstance(field_size, int) or field_size < 1:
            raise ValueError("field_size must be an integer >= 1")
        if not isinstance(tile_size, int) or tile_size < 1:
            raise ValueError("tile_size must be an integer >= 1")
        if field_size % tile_size != 0:
            raise ValueError("field_size must be divisible by tile_size")
        if not isinstance(pad_factor, int) or pad_factor < 1:
            raise ValueError("pad_factor must be an integer >= 1")
        if wavelength <= 0 or pitch <= 0 or z <= 0:
            raise ValueError("wavelength, pitch, z must be positive")
        if bandlimit:
            validate_shifted_asm_mask_options(
                mask_type, boundary_weight, mask_delta_pixels,
                nyquist_average=nyquist_average,
            )

        self.field_size = field_size
        self.tile_size = tile_size
        self.tiles_per_axis = field_size // tile_size
        self.pad_factor = pad_factor
        self.bandlimit = bandlimit
        self.mask_type = mask_type
        self.boundary_weight = boundary_weight
        self.mask_delta_pixels = mask_delta_pixels
        self.nyquist_average = nyquist_average

        fft_size = pad_factor * tile_size
        FX, FY = shifted_asm_frequency_grid(fft_size, pitch)
        radicand = wavelength**(-2) - FX.square() - FY.square()
        propagating = radicand > 0
        fz = torch.sqrt(torch.clamp(radicand, min=0))

        coordinates = [
            (row, column)
            for row in range(self.tiles_per_axis)
            for column in range(self.tiles_per_axis)
        ]
        transfer_functions = []
        for output_row, output_column in coordinates:
            output_transfers = []
            for input_row, input_column in coordinates:
                shift_x = (output_row - input_row) * tile_size * pitch
                shift_y = (output_column - input_column) * tile_size * pitch
                phase = 2 * math.pi * (
                    z * fz + shift_x * FX + shift_y * FY
                )
                transfer = torch.exp(1j * phase).to(torch.complex64)
                if bandlimit:
                    mask = shifted_asm_bandlimit_mask(
                        FX,
                        FY,
                        wavelength=wavelength,
                        z=z,
                        pitch=pitch,
                        shift_x=shift_x,
                        shift_y=shift_y,
                        mask_type=mask_type,
                        boundary_weight=boundary_weight,
                        mask_delta_pixels=mask_delta_pixels,
                        nyquist_average=nyquist_average,
                    )
                    transfer = transfer * mask
                else:
                    transfer = transfer * propagating
                output_transfers.append(transfer)
            transfer_functions.append(torch.stack(output_transfers))

        self.register_buffer(
            "transfer_functions",
            torch.stack(transfer_functions),
        )

    def forward(self, field: torch.Tensor) -> torch.Tensor:
        """Propagate one complex ``field_size x field_size`` wavefront."""
        expected_shape = (self.field_size, self.field_size)
        if field.ndim != 2 or tuple(field.shape) != expected_shape:
            raise ValueError(
                f"field must have shape {expected_shape}, got {tuple(field.shape)}"
            )
        if not torch.is_complex(field):
            raise TypeError("field must be complex")

        tile_size = self.tile_size
        tile_count = self.tiles_per_axis**2
        input_tiles = (
            field.reshape(
                self.tiles_per_axis,
                tile_size,
                self.tiles_per_axis,
                tile_size,
            )
            .permute(0, 2, 1, 3)
            .reshape(tile_count, tile_size, tile_size)
        )

        fft_size = self.pad_factor * tile_size
        offset = (fft_size - tile_size) // 2
        padded = field.new_zeros((tile_count, fft_size, fft_size))
        padded[
            :,
            offset:offset + tile_size,
            offset:offset + tile_size,
        ] = input_tiles

        spectra = torch.fft.fft2(padded)
        propagated = torch.fft.ifft2(
            spectra.unsqueeze(0) * self.transfer_functions
        )
        output_tiles = propagated[
            :,
            :,
            offset:offset + tile_size,
            offset:offset + tile_size,
        ].sum(dim=1)

        tiled = output_tiles.reshape(
            self.tiles_per_axis,
            self.tiles_per_axis,
            tile_size,
            tile_size,
        )
        return tiled.permute(0, 2, 1, 3).reshape(expected_shape)


@torch.no_grad()
def assemble_shifted_sequential(
    field: torch.Tensor,
    *,
    tile_size: int,
    wavelength: float,
    z: float,
    pitch: float,
    pad_factor: int = 2,
    bandlimit: bool = True,
    mask_type: str = "hard",
    boundary_weight: float = 0.5,
    mask_delta_pixels: float = 16.0,
    nyquist_average: bool = False,
    progress=None,
) -> torch.Tensor:
    """Accumulate input fields in row-major order for each output tile."""
    n = field.shape[-1]
    tiles = [
        (row, col, slice(row * tile_size, (row + 1) * tile_size),
         slice(col * tile_size, (col + 1) * tile_size))
        for row in range(n // tile_size) for col in range(n // tile_size)
    ]
    out = torch.zeros_like(field)
    for index, (out_row, out_col, out_rows, out_cols) in enumerate(tiles):
        target = field.new_zeros((tile_size, tile_size))
        for in_row, in_col, in_rows, in_cols in tiles:
            target += shifted_asm_tile(
                field[in_rows, in_cols], wavelength=wavelength, z=z, pitch=pitch,
                shift_x=(out_row - in_row) * tile_size * pitch,
                shift_y=(out_col - in_col) * tile_size * pitch,
                pad_factor=pad_factor, bandlimit=bandlimit, mask_type=mask_type,
                boundary_weight=boundary_weight, mask_delta_pixels=mask_delta_pixels,
                nyquist_average=nyquist_average,
            )
        out[out_rows, out_cols] = target
        if progress is not None:
            progress(index + 1, len(tiles))
    return out
