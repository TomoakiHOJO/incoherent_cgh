"""Frequency-domain diagnostics for sampled fields and shifted ASM masks."""

import numpy as np
import torch

from optics.shifted_asm import center_pad_shifted_asm_tile, shifted_asm_bandlimit_mask, shifted_asm_frequency_grid


def shifted_tile_masks(weight, *, field_size, tile_size, fft_size, pitch,
                       wavelength, z, output_tile, mask_type="hard", mask_delta_pixels=16.0):
    fx, fy = shifted_asm_frequency_grid(fft_size, pitch)
    masks = []
    for row in range(field_size//tile_size):
        for col in range(field_size//tile_size):
            mask = shifted_asm_bandlimit_mask(
                fx, fy, wavelength=wavelength, z=z, pitch=pitch,
                shift_x=(output_tile[0]-row)*tile_size*pitch,
                shift_y=(output_tile[1]-col)*tile_size*pitch,
                mask_type=mask_type, boundary_weight=weight, mask_delta_pixels=mask_delta_pixels)
            masks.append(torch.fft.fftshift(mask).numpy())
    return np.stack(masks)


def tile_spectra(
    field: torch.Tensor,
    tile_list,
    *,
    pad_factor: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute every padded tile FFT once and return spectra and powers."""
    spectra = []
    powers = []
    for _, _, row_slice, column_slice in tile_list:
        padded, _ = center_pad_shifted_asm_tile(
            field[row_slice, column_slice], pad_factor
        )
        spectrum = torch.fft.fft2(padded)
        spectra.append(spectrum)
        powers.append(torch.abs(spectrum).square().to(torch.float64))
    return torch.stack(spectra), torch.stack(powers)


def retained_fraction(power: torch.Tensor, mask: torch.Tensor) -> float:
    total = power.sum()
    if total.item() <= 0:
        return 0.0
    # The band-limit mask weights amplitudes, so spectral power uses |mask|^2.
    eta = (power * mask.abs().square()).sum() / total
    return float(torch.clamp(eta, 0.0, 1.0).item())


def shifted_tile_pair_mask(
    FX: torch.Tensor,
    FY: torch.Tensor,
    input_coordinate: tuple[int, int],
    output_coordinate: tuple[int, int],
    z: float,
    *, tile_size, pitch, wavelength,
) -> torch.Tensor:
    shift_x = (output_coordinate[0] - input_coordinate[0]) * tile_size * pitch
    shift_y = (output_coordinate[1] - input_coordinate[1]) * tile_size * pitch
    return shifted_asm_bandlimit_mask(
        FX,
        FY,
        wavelength=wavelength,
        z=z,
        pitch=pitch,
        shift_x=shift_x,
        shift_y=shift_y,
    )


def calculate_eta_matrix(
    powers: torch.Tensor,
    tile_list,
    FX: torch.Tensor,
    FY: torch.Tensor,
    z: float,
    *, mask_for_pair,
) -> np.ndarray:
    count = len(tile_list)
    eta = np.zeros((count, count), dtype=np.float64)
    for input_index, (input_row, input_column, _, _) in enumerate(tile_list):
        input_coordinate = (input_row, input_column)
        for output_index, (output_row, output_column, _, _) in enumerate(tile_list):
            mask = mask_for_pair(
                FX,
                FY,
                input_coordinate,
                (output_row, output_column),
                z,
            )
            eta[input_index, output_index] = retained_fraction(
                powers[input_index], mask
            )
    if not np.all((eta >= 0) & (eta <= 1)):
        raise RuntimeError("eta contains a value outside [0, 1]")
    return eta


def local_spectra(field,t,pad_factor):
    nt=field.shape[0]//t; m=t*pad_factor; off=(m-t)//2
    tiles=field.reshape(nt,t,nt,t).permute(0,2,1,3).reshape(nt*nt,t,t)
    padded=field.new_zeros((nt*nt,m,m));padded[:,off:off+t,off:off+t]=tiles
    return torch.fft.fft2(padded)


def decomposition(value,dc,region):
    a,b=dc[region],(value-dc)[region]
    dc_power=float(a.abs().square().mean());other=float(b.abs().square().mean())
    cross=float((2*(a.conj()*b).real).mean());total=float(value[region].abs().square().mean())
    assert abs(dc_power+other+cross-total)<5e-6
    return dict(dc_mean_intensity=dc_power,non_dc_mean_intensity=other,interference=cross,total_mean_intensity=total,
                net_non_dc_effect=other+cross,dc_only_power_over_total=dc_power/total)


def continuous_profile(bins: np.ndarray, shift_pixels: int, mode: str, delta: float, *, fft_size, pitch, wavelength, z):
    """Evaluate the exact, nonparaxial ky=0 profile between the FFT samples."""
    fx = bins / (fft_size * pitch)
    fz = np.sqrt(wavelength ** -2 - fx ** 2)
    q = np.abs(shift_pixels - z * fx / (fz * pitch))
    if mode == "hard":
        return (q < fft_size / 2).astype(float) + .5 * (q == fft_size / 2)
    if mode == "soft":
        t = np.clip((q - fft_size / 2) / delta, -1, 1)
        return .5 * (1 - np.sin(np.pi * t / 2))
    t = np.clip((q - (fft_size / 2 - 2 * delta)) / (2 * delta), 0, 1)
    return .5 * (1 + np.cos(np.pi * t))


def boundary_bin(shift_pixels: int, sign: int, *, fft_size, pitch, wavelength, z):
    walkoff = (shift_pixels + sign * fft_size / 2) * pitch
    return fft_size * pitch * walkoff / (wavelength * np.sqrt(z ** 2 + walkoff ** 2))


def power_gain(op, projection=None, iterations=30, *, field_size, seed=731):
    torch.manual_seed(seed)
    u = torch.randn((field_size, field_size), dtype=torch.complex128)
    for _ in range(iterations):
        if projection:
            u = projection(u)
        u /= torch.linalg.vector_norm(u)
        v = op.adjoint(op.apply(u))
        u = projection(v) if projection else v
    u /= torch.linalg.vector_norm(u)
    return _operator_norm2(op.apply(u)), u


def _operator_norm2(u):
    return float(u.abs().square().sum())
