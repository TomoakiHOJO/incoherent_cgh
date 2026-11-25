"""Replay fixed RNG regions independently of propagation tile size/order."""
import torch

from optics.incoherent import RandomTiledWavefrontReplay


class _RegionWindow:
    dtype = torch.complex64

    def __init__(self, wave, region_size):
        self.wave, self.region_size = wave, region_size

    def __getitem__(self, window):
        x, y = window
        r = self.region_size
        if x.start % r == y.start % r == 0 and x.stop-x.start == y.stop-y.start == r:
            return self.wave[window]
        output = torch.empty((x.stop-x.start, y.stop-y.start), dtype=self.dtype,
                             device=self.wave.device)
        for row in range(x.start // r * r, x.stop, r):
            for column in range(y.start // r * r, y.stop, r):
                value = self.wave[(slice(row, row+r), slice(column, column+r))]
                x0, x1 = max(x.start, row), min(x.stop, row+r)
                y0, y1 = max(y.start, column), min(y.stop, column+r)
                output[x0-x.start:x1-x.start, y0-y.start:y1-y.start].copy_(
                    value[x0-row:x1-row, y0-column:y1-column]
                )
                del value
        return output


class RegionWavefrontReplay:
    """Only seed metadata is retained; every requested wave value is regenerated."""

    def __init__(self, count, size, generator, *, region_size):
        self.regions = RandomTiledWavefrontReplay(
            count, size, generator, tile_size=region_size, generate_on_device=True,
        )
        self.size, self.region_size = size, region_size

    def __len__(self):
        return len(self.regions)

    def batches(self, batch_size, device):
        for (wave,) in self.regions.batches(batch_size, device):
            yield (_RegionWindow(wave, self.region_size),)
