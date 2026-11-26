"""Patch assembly and residual diagnostics for output-tile boundaries."""

import numpy as np


def place(output, patch, r, c, weight=None, denominator=None, trim=0):
    N = output.shape[0]
    T = patch.shape[0]
    r0, c0 = max(r + trim, 0), max(c + trim, 0)
    r1, c1 = min(r + T - trim, N), min(c + T - trim, N)
    sr, sc = slice(r0-r, r1-r), slice(c0-c, c1-c)
    if weight is None:
        output[r0:r1, c0:c1] = patch[sr, sc]
    else:
        w = weight[sr, sc]
        output[r0:r1, c0:c1] += patch[sr, sc] * w
        denominator[r0:r1, c0:c1] += w


def jump_rms(error, cuts):
    jumps = [error[x, :] - error[x-1, :] for x in cuts]
    jumps += [error[:, x] - error[:, x-1] for x in cuts]
    return float(np.sqrt(np.mean(np.square(np.stack(jumps)))))


def metrics(field, full, target, *, tile_size):
    N, T = field.shape[0], tile_size
    intensity, reference = np.abs(field)**2, np.abs(full)**2
    error = intensity.astype(np.float64) - reference
    cuts = list(range(T, N, T))
    shifted_cuts = list(range(T // 2, N, T))
    near = np.zeros((N, N), dtype=bool)
    for x in cuts:
        near[x-4:x+4, :] = True
        near[:, x-4:x+4] = True
    return dict(mse_vs_full=float(np.mean(error**2)),
                mse_vs_target=float(np.mean((intensity.astype(np.float64)-target)**2)),
                mean_intensity=float(intensity.mean()),
                total_intensity_ratio_to_full=float(intensity.sum()/reference.sum()),
                residual_jump_rms_at_original_64_grid=jump_rms(error, cuts),
                residual_jump_rms_at_shifted_grid=jump_rms(error, shifted_cuts),
                residual_mse_boundary_band_4px=float(np.mean(error[near]**2)),
                residual_mse_elsewhere=float(np.mean(error[~near]**2)),
                intensity_bias_per_tile=[[float(error[r:r+T,c:c+T].mean())
                    for c in range(0,N,T)] for r in range(0,N,T)])
