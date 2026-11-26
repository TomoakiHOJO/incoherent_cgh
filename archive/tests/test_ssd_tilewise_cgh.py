import pytest
import torch

from optics.incoherent import RandomTiledWavefrontReplay
from optics.incoherent_tile_propagation import IncoherentTilePropagation
from archive.optics.ssd_tilewise_cgh import SSDCoherentUpdate, SSDFullTilesCUpdate, supported_inputs
from archive.optics.tilewise_cgh import CoherentTilewiseUpdate, IncoherentTilewiseUpdate, optics_options


@pytest.mark.parametrize("method", ("asm", "c"))
def test_ssd_coherent_matches_resident(tmp_path, method):
    n, tile = 32, 8
    target = torch.rand(n, n, generator=torch.Generator().manual_seed(11))
    disk = SSDCoherentUpdate(tmp_path, n, tile, "cpu", method=method)
    disk.initialize(target.numpy())
    baseline = CoherentTilewiseUpdate(
        torch.from_numpy(disk.phase.copy()), torch.zeros(()), target, tile, method,
    )

    for origin in ((-2, 3), (25, 17)) if method == "c" else (None, None):
        expected, residual = baseline.forward(origin)
        baseline.backward(origin, residual)
        baseline.adam.apply()
        actual = disk.forward(origin)
        disk.backward(origin)
        disk.update()
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
        torch.testing.assert_close(torch.from_numpy(disk.phase), baseline.phase, atol=2e-6, rtol=2e-5)
        torch.testing.assert_close(disk.alpha, baseline.log_amplitude, atol=2e-6, rtol=2e-5)


@pytest.mark.parametrize("paired", (False, True))
def test_ssd_tiled_c_matches_resident_multistep(tmp_path, paired):
    n, tile = 24, 8
    target = torch.rand(n, n, generator=torch.Generator().manual_seed(11))
    disk = SSDFullTilesCUpdate(tmp_path, n, tile, "cpu", paired=paired)
    disk.initialize(target.numpy())
    baseline = IncoherentTilewiseUpdate(
        torch.from_numpy(disk.amplitude.copy()), torch.from_numpy(disk.phase.copy()),
        target, tile, "tiled", "c",
    )
    rng = torch.Generator().manual_seed(43)
    for origin in ((-3, 1), (19, 16)):
        source = RandomTiledWavefrontReplay(3, n, rng, tile_size=tile)
        expected, residual = baseline.forward(origin, source)
        baseline.update(baseline.backward(origin, source, residual))
        actual = disk.forward(source, origin)
        disk.backward(source)
        disk.update()
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
        for array, ref, first, second, ref_m, ref_v in zip(
                disk.adam.parameters, baseline.adam.parameters,
                disk.adam.moments, disk.adam.variances, baseline.adam.m, baseline.adam.v):
            torch.testing.assert_close(torch.from_numpy(array), ref, atol=2e-6, rtol=2e-5)
            torch.testing.assert_close(torch.from_numpy(first), ref_m, atol=2e-8, rtol=2e-5)
            torch.testing.assert_close(torch.from_numpy(second), ref_v, atol=2e-9, rtol=2e-5)


def test_support_cull_only_discards_exactly_zero_transfers():
    n, tile = 96, 16
    op = IncoherentTilePropagation(
        execution_mode="memory", transfer_phase_dtype=torch.float32,
        **optics_options(n, tile, .00015),
    )
    value = torch.ones(tile, tile, dtype=torch.complex64)
    for origin in ((0, 0), (43, 52), (-7, 91)):
        selected = {inp for inp, _ in supported_inputs(op, origin)}
        skipped = set(op.origins) - selected
        assert skipped and selected
        for inp in skipped:
            shift = (origin[0] - inp[0], origin[1] - inp[1])
            assert not op._transfer(shift, value).count_nonzero().item()
