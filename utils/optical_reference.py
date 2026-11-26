"""Independent controls used to check production optical operators."""

import math
from types import SimpleNamespace

import torch

from optics.propagation import AngularSpectrum
from optics import shifted_asm as shifted


def relative_error(value, reference):
    return float(torch.linalg.vector_norm(value-reference) /
                 torch.linalg.vector_norm(reference).clamp_min(1e-20))


def inclusive_mask(fx, fy, **kw):
    rad = kw["wavelength"]**-2 - fx.square() - fy.square()
    valid = rad > 0
    fz = torch.where(valid, rad.clamp(min=0).sqrt(), torch.ones_like(rad))
    gx = kw["shift_x"] - kw["z"] * fx/fz
    gy = kw["shift_y"] - kw["z"] * fy/fz
    bound = fx.shape[0]*kw["pitch"]/2
    return valid & (gx.abs() <= bound) & (gy.abs() <= bound)


def output_tiles_to_plane(tiles, ntiles, tile_size):
    return (tiles.reshape(ntiles, ntiles, tile_size, tile_size)
            .permute(0, 2, 1, 3).reshape(ntiles*tile_size, ntiles*tile_size))


def full_asm(field, z, p):
    n = p["field_size"]
    cfg = SimpleNamespace(nx=n, ny=n, lambdas=p["wavelength_metres"])
    model = AngularSpectrum(cfg, z, p["pitch_metres"], p["pitch_metres"],
                            pad_factor=p["full_pad_factor"])
    output = model(field)
    m = n*p["full_pad_factor"]
    offset = (m-n)//2
    padded = field.new_zeros((m, m))
    padded[offset:offset+n, offset:offset+n] = field
    spectrum = torch.fft.fft2(padded)
    propagated = torch.fft.ifft2(spectrum*model.otf)
    torch.testing.assert_close(output, propagated[offset:offset+n, offset:offset+n])
    torch.testing.assert_close(propagated.abs().square().sum(), field.abs().square().sum(),
                               rtol=2e-6, atol=0.01)
    fx, fy = shifted.shifted_asm_frequency_grid(m, p["pitch_metres"])
    fz = (p["wavelength_metres"]**-2-fx.square()-fy.square()).clamp(min=0).sqrt()
    h64 = torch.exp(2j*math.pi*z*fz).to(field.dtype)
    control = torch.fft.ifft2(spectrum*h64)[offset:offset+n, offset:offset+n]
    return output, control, propagated
