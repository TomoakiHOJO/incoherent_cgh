import torch

from optics.image_utils import mean_squared_error
from torch import nn

from optics.propagation import AngularSpectrum


class CompressivePropagationRandom(nn.Module):
    """
    CP-R (Compressive Propagation with Random wavefronts)

    Each random wavefront is spatial-frequency filtered,
    modulated by a phase-only hologram, propagated coherently,
    and finally the intensities are averaged.
    """

    def __init__(
        self,
        cfg,
        z,
        pitch_x,
        pitch_y,
        num_wavefronts=30,
        pupil_diameter_pixels=90,
    ):
        super().__init__()

        self.nx = cfg.nx
        self.ny = cfg.ny

        self.num_wavefronts = num_wavefronts

        self.propagation = AngularSpectrum(
            cfg=cfg,
            z=z,
            pitch_x=pitch_x,
            pitch_y=pitch_y,
        )

        # -------------------------------------------------------------
        # Circular pupil in spatial-frequency domain
        # -------------------------------------------------------------
        yy, xx = torch.meshgrid(
            torch.arange(self.ny),
            torch.arange(self.nx),
            indexing="ij",
        )

        cy = self.ny // 2
        cx = self.nx // 2

        radius = pupil_diameter_pixels / 2

        pupil = (
            (xx - cx) ** 2
            + (yy - cy) ** 2
            <= radius ** 2
        ).float()

        self.register_buffer("pupil", pupil)


    def spatial_frequency_filter(self, field):
        """
        field:
            (..., ny, nx)
        """

        spectrum = torch.fft.fftshift(
            torch.fft.fft2(field, norm="ortho"),
            dim=(-2, -1),
        )

        filtered_spectrum = spectrum * self.pupil

        filtered_field = torch.fft.ifft2(
            torch.fft.ifftshift(
                filtered_spectrum,
                dim=(-2, -1),
            ),
            norm="ortho",
        )

        return filtered_field


    def forward(self, phase):
        """
        phase:
            phase-only hologram [ny, nx]

        return:
            averaged intensity [ny, nx]
        """

        device = phase.device

        # -------------------------------------------------------------
        # 1. Generate M random wavefronts
        # -------------------------------------------------------------
        random_phase = (
            2
            * torch.pi
            * torch.rand(
                (
                    self.num_wavefronts,
                    self.ny,
                    self.nx,
                ),
                device=device,
            )
        )

        random_wavefronts = torch.exp(
            1j * random_phase
        )

        # -------------------------------------------------------------
        # 2. Spatial-frequency filtering
        # -------------------------------------------------------------
        illumination = self.spatial_frequency_filter(
            random_wavefronts
        )

        # 入射パワーが iteration ごとに大きく変わらないようにする
        power = torch.mean(
            torch.abs(illumination) ** 2,
            dim=(-2, -1),
            keepdim=True,
        )

        illumination = (
            illumination
            / torch.sqrt(power + 1e-8)
        )

        # -------------------------------------------------------------
        # 3. Phase-only hologram modulation
        # -------------------------------------------------------------
        hologram = torch.exp(1j * phase)

        field_at_slm = (
            illumination
            * hologram.unsqueeze(0)
        )

        # -------------------------------------------------------------
        # 4. Coherent propagation for each wavefront
        # -------------------------------------------------------------
        field_at_screen = self.propagation(
            field_at_slm
        )

        # -------------------------------------------------------------
        # 5. Incoherent integration
        # -------------------------------------------------------------
        intensity_each = (
            torch.abs(field_at_screen) ** 2
        )

        intensity = torch.mean(
            intensity_each,
            dim=0,
        )

        return intensity


def cpr_inverse_step(propagator, phase, target, optimizer):
    """Update phase once from a freshly sampled CP-R intensity."""
    optimizer.zero_grad()
    prediction = propagator(phase)
    loss = mean_squared_error(target, prediction)
    loss.backward()
    optimizer.step()
    return loss
