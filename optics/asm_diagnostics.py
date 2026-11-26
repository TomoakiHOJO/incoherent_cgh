"""Full-window ASM operations used by propagation comparisons."""

import torch


def make_center_padded_asm(n: int, pad_factor: int, wavelength: float, pitch: float, z: float, device: str):
    """Create centered zero-padded plain ASM, with cached H; no band-limit."""
    import torch
    from torch import nn
    import torch.nn.functional as F

    class CenterPaddedASM(nn.Module):
        def __init__(self):
            super().__init__()
            m = n * pad_factor
            fx = torch.fft.fftfreq(m, d=pitch, dtype=torch.float64)
            FX, FY = torch.meshgrid(fx, fx, indexing="ij")
            radicand = wavelength**(-2) - FX.square() - FY.square()
            fz = torch.sqrt(torch.clamp(radicand, min=0))
            h = torch.exp(1j * 2 * torch.pi * z * fz)
            self.register_buffer("h", h.to(torch.complex64))
            self.m = m

        def forward(self, u):
            a = (self.m - n) // 2
            b = self.m - n - a
            padded = F.pad(u, (a, b, a, b))
            v = torch.fft.ifft2(torch.fft.fft2(padded) * self.h)
            return v[a:a+n, a:a+n]

    return CenterPaddedASM().to(device)


def propagate_without_crop(field, propagation):
    """Apply ASM on the full padded work grid and return that grid."""
    nx, ny = field.shape[-2:]
    padded_nx, padded_ny = propagation.otf.shape[-2:]
    offset_x, offset_y = (padded_nx - nx) // 2, (padded_ny - ny) // 2
    padded = field.new_zeros((*field.shape[:-2], padded_nx, padded_ny))
    padded[..., offset_x:offset_x + nx, offset_y:offset_y + ny] = field
    return torch.fft.ifft2(torch.fft.fft2(padded) * propagation.otf)


def sum_tiled_full_asm(field, propagator, tiles, reference, *, tile_size, progress=None):
    """Decompose a full-window ASM into the complex contributions of every input tile."""
    output_tiles = [field.new_zeros((tile_size, tile_size)) for _ in tiles]
    for input_id, input_slice in enumerate(tiles):
        input_field = torch.zeros_like(field)
        input_field[input_slice] = field[input_slice]
        propagated = propagator(input_field)
        for output_id, output_slice in enumerate(tiles):
            output_tiles[output_id] += propagated[output_slice]
        if progress is not None:
            progress(input_id + 1, len(tiles))
    output = torch.empty_like(reference)
    for output_slice, contribution in zip(tiles, output_tiles):
        output[output_slice] = contribution
    return output
