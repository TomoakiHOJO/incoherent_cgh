"""Batched two-plane shifted ASM with explicit subsets of input and phase tiles."""
from __future__ import annotations

import torch
from torch import nn

from optics.incoherent_tile_propagation import IncoherentTilePropagation
from optics.shifted_asm_patch import _validate_geometry


class SubsampledIncoherentPropagation(nn.Module):
    """Coherently sum spectra before IFFT, sharing the ordinary tile transfers."""

    def __init__(self, field_size, tile_size, wavelength, pitch, zh, z1, *,
                 transfer_phase_dtype=torch.float32, mask_type="soft",
                 mask_delta_pixels=16., boundary_weight=.5, nyquist_average=True):
        super().__init__()
        options = dict(field_size=field_size, tile_size=tile_size, wavelength=wavelength,
                       pitch=pitch, pad_factor=2, bandlimit=True, mask_type=mask_type,
                       mask_delta_pixels=mask_delta_pixels, boundary_weight=boundary_weight,
                       nyquist_average=nyquist_average)
        self.zh = IncoherentTilePropagation(execution_mode="speed", z=zh,
                                            transfer_phase_dtype=transfer_phase_dtype, **options)
        self.screen = IncoherentTilePropagation(execution_mode="speed", z=z1,
                                                transfer_phase_dtype=transfer_phase_dtype, **options)
        self.axis = field_size // tile_size
        self.tile = tile_size
        self.count = self.axis**2
        self._grid_key, self._grids = None, None

    def _as_tiles(self, field):
        t, a = self.tile, self.axis
        return (field.unflatten(-2, (a,t)).unflatten(-1, (a,t))
                .transpose(-2, -3).flatten(-4, -3))

    def _as_field(self, tiles):
        return (tiles.unflatten(-3, (self.axis, self.axis)).transpose(-2, -3)
                .flatten(-4, -3).flatten(-2))

    def _grid(self, prop, field):
        # Reuse transfers for equal shifts. The cache is owned by this model and
        # rebuilt following a dtype/device change; stage matrices hold only H.
        cache = {}
        columns = []
        for out_top, out_left in prop.origins:
            row = []
            for in_top, in_left in prop.origins:
                shift = out_top - in_top, out_left - in_left
                if shift not in cache:
                    cache[shift] = prop._transfer(shift, field)
                row.append(cache[shift])
            columns.append(torch.stack(row))
        return torch.stack(columns).transpose(0,1).contiguous()

    def _fft(self, tiles, prop):
        m = prop.fft_size
        work = tiles.new_zeros((*tiles.shape[:-2], m, m))
        work[..., *prop.crop] = tiles
        return torch.fft.fft2(work)

    def _propagate(self, tiles, transfers, prop):
        # For every frequency, multiply [wave, input] by [input, output].
        # The summed spectrum needs just one inverse FFT per output tile.
        spectra = self._fft(tiles, prop)
        b, inputs, m, _ = spectra.shape
        outputs = transfers.shape[1]
        lhs = spectra.reshape(b,inputs,m*m).permute(2,0,1)
        rhs = transfers.reshape(inputs,outputs,m*m).permute(2,0,1)
        summed = torch.bmm(lhs,rhs).permute(1,2,0).reshape(b,outputs,m,m)
        return torch.fft.ifft2(summed)[..., *prop.crop]

    def forward(self, amplitude, phase, waves, *, amplitude_tiles=None, phase_tiles=None, origin=None):
        """Return wave-averaged intensity on the full screen or one output patch."""
        n = self.zh.field_size
        if waves.ndim != 3 or waves.shape[-2:] != (n,n) or not waves.is_complex():
            raise ValueError("Expected complex waves with shape (M,N,N)")
        if amplitude.shape != (n,n) or phase.shape != (n,n):
            raise ValueError("Holograms must have the configured spatial shape")
        key = waves.device, waves.dtype
        if self._grid_key != key:
            self._grids = {}
            self._grid_key = key
        if "zh" not in self._grids:
            self._grids["zh"] = self._grid(self.zh, waves)
        zh = self._grids["zh"]
        input_field = self._as_tiles(waves)
        amplitude = self._as_tiles(amplitude)
        phase = self._as_tiles(phase)
        if amplitude_tiles is not None:
            input_field = input_field.index_select(-3, amplitude_tiles)
            amplitude = amplitude.index_select(-3, amplitude_tiles)
            zh = zh.index_select(0, amplitude_tiles)
        if phase_tiles is not None:
            phase = phase.index_select(-3, phase_tiles)
            zh = zh.index_select(1, phase_tiles)
        modulated = self._propagate(input_field * amplitude, zh, self.zh) * torch.exp(1j * phase)
        if origin is None:
            if "z1" not in self._grids:
                self._grids["z1"] = self._grid(self.screen, waves)
            transfer = self._grids["z1"]
        else:
            _validate_geometry(n, self.tile, self.tile, *origin, allow_partial=True)
            transfer = self.screen._transfers(waves, *origin, base_transfer=self.screen.base).unsqueeze(1)
        if phase_tiles is not None:
            transfer = transfer.index_select(0, phase_tiles)
        intensity = self._propagate(modulated, transfer, self.screen).abs().square().mean(0)
        return self._as_field(intensity) if origin is None else intensity.squeeze(0)
