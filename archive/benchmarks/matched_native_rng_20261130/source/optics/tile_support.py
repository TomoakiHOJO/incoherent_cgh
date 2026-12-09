"""Conservative, allocation-free support bounds for soft shifted-ASM masks."""

from itertools import product
import math


def support_radius(propagator):
    """Return a pixel radius outside which every frequency/Nyquist alias is zero.

    None means that this proof is unavailable and all input tiles must be used.
    One extra pixel protects the bound against frequency/phase rounding.
    """
    pitch = propagator.pitch
    nyquist = .5 / pitch
    # Float32 frequency construction/radicand arithmetic can enlarge the
    # theoretical frequency bound slightly. Widen it and lower the fz bound;
    # near an evanescent threshold, fall back rather than claim a support proof.
    epsilon = 2**-23
    nyquist *= 1 + 8 * epsilon
    k_squared = propagator.wavelength**(-2)
    minimum_fz_sq = k_squared - 2 * nyquist**2 - 16*epsilon*(k_squared + 2*nyquist**2)
    if (propagator.mask_type != "soft" or not propagator.bandlimit
            or minimum_fz_sq <= 0 or not math.isfinite(minimum_fz_sq)
            or not math.isfinite(propagator.z) or propagator.z <= 0):
        return None
    return math.ceil(
        propagator.fft_size / 2 + propagator.mask_delta_pixels
        + abs(propagator.z) * nyquist / (math.sqrt(minimum_fz_sq) * pitch) + 1
    )


def supported_inputs(propagator, origin):
    """Enumerate only potentially nonzero input pairs, without making H or masks."""
    radius = support_radius(propagator)
    if radius is None:
        return zip(propagator.origins, propagator.windows)
    tile = propagator.tile_size

    def grid(center):
        first = max(0, math.ceil((center - radius) / tile) * tile)
        last = min(propagator.field_size - tile, center + radius)
        return range(first, last + 1, tile)

    return ((pair, (slice(pair[0], pair[0] + tile), slice(pair[1], pair[1] + tile)))
            for pair in product(grid(origin[0]), grid(origin[1])))


def window_at(origin, size):
    x, y = origin
    return slice(x, x + size), slice(y, y + size)
