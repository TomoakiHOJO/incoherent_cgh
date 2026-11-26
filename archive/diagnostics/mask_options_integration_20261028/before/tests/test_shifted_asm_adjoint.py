import unittest

import torch

from optics.shifted_asm import shifted_asm_tile
from optics.shifted_asm_adjoint import shifted_asm_tile_adjoint


class ShiftedAsmAdjointTest(unittest.TestCase):
    def test_complex_inner_products(self):
        torch.manual_seed(7)
        for pad_factor in (1, 2, 4):
            for bandlimit in (False, True):
                # FFT16 has half-period 8 pixels; include endpoint weights
                # in the forward/adjoint consistency check.
                for shift_pixels in ((0, 0), (3, -2), (8, 0), (8, 8)):
                    real = torch.randn((8, 8))
                    imag = torch.randn((8, 8))
                    input_tile = torch.complex(real, imag)
                    real = torch.randn((8, 8))
                    imag = torch.randn((8, 8))
                    test_tile = torch.complex(real, imag)
                    kwargs = {
                        "wavelength": 633e-9,
                        "z": 0.03,
                        "pitch": 10e-6,
                        "shift_x": shift_pixels[0] * 10e-6,
                        "shift_y": shift_pixels[1] * 10e-6,
                        "pad_factor": pad_factor,
                        "bandlimit": bandlimit,
                    }
                    forward = shifted_asm_tile(input_tile, **kwargs)
                    adjoint = shifted_asm_tile_adjoint(test_tile, **kwargs)
                    left = torch.vdot(forward.reshape(-1), test_tile.reshape(-1))
                    right = torch.vdot(input_tile.reshape(-1), adjoint.reshape(-1))
                    torch.testing.assert_close(
                        left, right, rtol=3e-5, atol=3e-5
                    )


if __name__ == "__main__":
    unittest.main()
