"""Small regressions for the shared experiment algorithms."""

import ast
import random
from pathlib import Path
from types import SimpleNamespace

import torch

from optics.coherent_inverse import coherent_mse_step
from optics.image_utils import mean_squared_error
from optics.patch_sampling import sample_grid_patch, sample_inside_patch, sample_overlapping_patch
from optics.shifted_asm import assemble_shifted_sequential, shifted_asm_tile


def test_entrypoints_and_shared_modules_have_no_experiment_or_archive_imports():
    root = Path(__file__).resolve().parents[1]
    experiments = {"examples", "example_inc"}
    experiment_modules = {
        path.stem for folder in experiments for path in (root / folder).glob("*.py")
        if path.stem != "__init__"
    }
    prohibited = experiments | experiment_modules | {"diagnostics", "archive"}
    violations = []
    for folder in sorted(experiments | {"optics", "utils"}):
        for path in (root / folder).glob("*.py"):
            for node in ast.walk(ast.parse(path.read_bytes(), filename=str(path))):
                if isinstance(node, ast.Import):
                    modules = [name.name for name in node.names]
                elif isinstance(node, ast.ImportFrom) and not node.level:
                    modules = [node.module]
                else:
                    continue
                if any(module.split(".")[0] in prohibited for module in modules):
                    violations.append(f"{path.relative_to(root)}:{node.lineno}")
    assert not violations


def test_patch_samplers_preserve_draw_order_and_rng_state():
    def grid_reference(rng):
        row, col = divmod(rng.randrange(16), 4)
        return row * 8, col * 8

    for sampler, expected in [
        (sample_inside_patch, lambda rng: (rng.randint(0, 24), rng.randint(0, 24))),
        (sample_overlapping_patch, lambda rng: (rng.randint(-7, 31), rng.randint(-7, 31))),
        (sample_grid_patch, grid_reference),
    ]:
        actual_rng, expected_rng = random.Random(137), random.Random(137)
        assert [sampler(32, 8, actual_rng) for _ in range(32)] == [expected(expected_rng) for _ in range(32)]
        assert actual_rng.getstate() == expected_rng.getstate()


def test_coherent_update_preserves_loss_gradients_and_adam_state():
    generator = torch.Generator().manual_seed(4)
    initial = torch.rand((4, 4), dtype=torch.float64, generator=generator)
    target = torch.rand((4, 4), dtype=torch.float64, generator=generator)
    expected_phase, actual_phase = [initial.clone().requires_grad_() for _ in range(2)]
    expected_scale, actual_scale = [torch.tensor(0., dtype=torch.float64, requires_grad=True) for _ in range(2)]
    expected = torch.optim.Adam((expected_phase, expected_scale), lr=.02)
    actual = torch.optim.Adam((actual_phase, actual_scale), lr=.02)
    buffers = SimpleNamespace()

    for _ in range(3):
        expected.zero_grad(set_to_none=True)
        field = torch.exp(expected_scale) * torch.exp(1j * expected_phase)
        intensity = torch.abs(torch.fft.fft2(field)) ** 2
        loss = mean_squared_error(target, intensity)
        loss.backward()
        expected.step()
        migrated = coherent_mse_step(
            actual, actual_phase, actual_scale, torch.fft.fft2, target, buffers, set_to_none=True,
        )
        torch.testing.assert_close(migrated, loss, rtol=0, atol=0)
        for reference, parameter in [(expected_phase, actual_phase), (expected_scale, actual_scale)]:
            torch.testing.assert_close(parameter, reference, rtol=0, atol=0)
            torch.testing.assert_close(parameter.grad, reference.grad, rtol=0, atol=0)
            for name, value in actual.state[parameter].items():
                torch.testing.assert_close(value, expected.state[reference][name], rtol=0, atol=0)


def test_sequential_reference_preserves_pair_accumulation_order():
    field = torch.randn((8, 8), generator=torch.Generator().manual_seed(11), dtype=torch.complex64)
    options = dict(wavelength=633e-9, z=.0003, pitch=10e-6, bandlimit=True)
    reference = torch.zeros_like(field)
    for out_row in (0, 4):
        for out_col in (0, 4):
            for in_row in (0, 4):
                for in_col in (0, 4):
                    reference[out_row:out_row + 4, out_col:out_col + 4] += shifted_asm_tile(
                        field[in_row:in_row + 4, in_col:in_col + 4],
                        shift_x=(out_row - in_row) * options["pitch"],
                        shift_y=(out_col - in_col) * options["pitch"], **options,
                    )
    actual = assemble_shifted_sequential(field, tile_size=4, **options)
    torch.testing.assert_close(actual, reference, rtol=0, atol=0)
