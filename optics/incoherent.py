"""Zh: 振幅面→位相面、Z1/Z2: 位相面→各スクリーン。"""
from pathlib import Path
from types import SimpleNamespace
import math
from numbers import Real
import numpy as np
import torch
from torch import nn
from optics.phase_utils import wrap_phase_in_place_
from optics.incoherent_streamed import StreamedIncoherentPatches
from optics.incoherent_tile_propagation import IncoherentTilePropagation
from optics.propagation import AngularSpectrum, MemoryEfficientAngularSpectrum
from optics.shifted_asm import TiledShiftedAngularSpectrum
from optics.shifted_asm_patch import ShiftedASMPatchPropagator


class _WavefrontBatchPropagation(nn.Module):
    def __init__(self, propagation):
        super().__init__()
        self.propagation = propagation

    def forward(self, fields):
        return torch.stack([self.propagation(field) for field in fields])


class ScreenPropagation(nn.Module):
    """スクリーンへの全体伝播と出力パッチ伝播。"""
    def __init__(self, full, patch=None):
        super().__init__()
        self.full, self.patch = full, patch

    def forward(self, fields, origin=None):
        if origin is None:
            return self.full(fields)
        if self.patch is None:
            raise ValueError('Patch origins require sampled_shifted')
        return self.patch(fields, *origin)


class IncoherentMultiPlane(nn.Module):
    """共通のZhと位相変調からZ1/Z2へ分岐。強度平均の辞書を返す。"""
    def __init__(self, size, ph, screens):
        super().__init__()
        self.shape, self.ph = (size, size), ph
        self.screens = nn.ModuleDict(screens)

    def forward(self, amplitude, phase, wavefronts, *, patches=None, phase_mask=None):
        if amplitude.shape != self.shape or phase.shape != self.shape:
            raise ValueError(f'amplitude and phase must have shape {self.shape}')
        if wavefronts.ndim != 3 or len(wavefronts) < 1 or wavefronts.shape[-2:] != self.shape:
            raise ValueError('wavefronts must have shape (M,N,N), M > 0')
        if patches and not set(patches) <= set(self.screens):
            raise ValueError('Unknown screen in patch origins')
        modulated = torch.exp(1j * phase) * self.ph(amplitude * wavefronts)
        if phase_mask is not None:
            if phase_mask.shape != self.shape:
                raise ValueError(f'phase_mask must have shape {self.shape}')
            modulated = modulated * phase_mask
        return {label: screen(modulated, (patches or {}).get(label)).abs().square().mean(0)
                for label, screen in self.screens.items()}


class IncoherentTwoHologram(IncoherentMultiPlane):
    """1スクリーンの通常ASM。位置引数はZh, Z1の順。"""
    def __init__(self, size, wavelength, pitch, zh, z1, pad_factor=2, *, ph=None, p1=None):
        cfg = SimpleNamespace(nx=size, ny=size, lambdas=wavelength)
        ph = AngularSpectrum(cfg, zh, pitch, pitch, pad_factor) if ph is None else ph
        p1 = AngularSpectrum(cfg, z1, pitch, pitch, pad_factor) if p1 is None else p1
        super().__init__(size, ph, {'Z1': ScreenPropagation(p1)})

    def forward(self, amplitude, phase, wavefronts, *, phase_mask=None):
        return super().forward(amplitude, phase, wavefronts, phase_mask=phase_mask)['Z1']


class IncoherentTiledTwoHologram(IncoherentTwoHologram):
    """Zh/Z1とも全タイルshifted ASMを使う1スクリーンモデル。"""
    def __init__(self, size, tile_size, wavelength, pitch, zh, z1,
                 pad_factor=2, bandlimit=True, *, mask_type='soft',
                 boundary_weight=0.5, mask_delta_pixels=16.0, nyquist_average=True):
        options = dict(field_size=size, tile_size=tile_size, wavelength=wavelength,
                       pitch=pitch, pad_factor=pad_factor, bandlimit=bandlimit,
                       mask_type=mask_type, boundary_weight=boundary_weight,
                       mask_delta_pixels=mask_delta_pixels, nyquist_average=nyquist_average)
        ph = _WavefrontBatchPropagation(TiledShiftedAngularSpectrum(z=zh, **options))
        p1 = _WavefrontBatchPropagation(TiledShiftedAngularSpectrum(z=z1, **options))
        super().__init__(size, wavelength, pitch, zh, z1, pad_factor, ph=ph, p1=p1)


def make_incoherent_model(size, wavelength, pitch, zh, z1, z2=None, *,
                          method_zh='asm', method_z1='asm', method_z2='asm',
                          tile_size=64, pad_factor=2, bandlimit=True,
                          mask_type='soft', boundary_weight=0.5,
                          mask_delta_pixels=16.0, nyquist_average=True,
                          execution_mode='legacy', skip_zero=False):
    """区間ごとの伝播法を選ぶ。sampled_shiftedの評価は全体伝播。"""
    if execution_mode not in ('legacy', 'memory', 'speed'):
        raise ValueError('Unknown incoherent execution mode')
    if skip_zero and execution_mode == 'legacy':
        raise ValueError('skip_zero requires memory or speed execution mode')
    if method_zh not in ('asm', 'shifted'):
        raise ValueError('Zh method must be asm or shifted')
    cfg = SimpleNamespace(nx=size, ny=size, lambdas=wavelength)
    options = dict(field_size=size, tile_size=tile_size, wavelength=wavelength,
                   pitch=pitch, pad_factor=pad_factor, bandlimit=bandlimit,
                   mask_type=mask_type, boundary_weight=boundary_weight,
                   mask_delta_pixels=mask_delta_pixels, nyquist_average=nyquist_average)

    def full(method, distance):
        if method == 'asm':
            if execution_mode == 'memory':
                return _WavefrontBatchPropagation(
                    MemoryEfficientAngularSpectrum(cfg, distance, pitch, pitch, pad_factor))
            return AngularSpectrum(cfg, distance, pitch, pitch, pad_factor)
        if execution_mode != 'legacy':
            return IncoherentTilePropagation(execution_mode=execution_mode, skip_zero=skip_zero,
                                             z=distance, **options)
        return _WavefrontBatchPropagation(TiledShiftedAngularSpectrum(z=distance, **options))

    screens = {}
    for label, distance, method in (('Z1', z1, method_z1), ('Z2', z2, method_z2)):
        if distance is None:
            continue
        if method not in ('asm', 'shifted', 'sampled_shifted'):
            raise ValueError(f'Unknown method for {label}: {method}')
        full_propagation = full(method, distance)
        patch = None
        if method == 'sampled_shifted':
            patch = (ShiftedASMPatchPropagator(z=distance, patch_size=tile_size,
                                               allow_partial=True, **options)
                     if execution_mode == 'legacy' else full_propagation)
        screens[label] = ScreenPropagation(full_propagation, patch)
    return IncoherentMultiPlane(size, full(method_zh, zh), screens)


def _validate_amplitude_max(value):
    if (isinstance(value, bool) or not isinstance(value, Real)
            or not math.isfinite(value) or value <= 0):
        raise ValueError('amplitude_max must be positive and finite')


def load_holograms(amplitude_path, phase_path, device='cpu', *, amplitude_max=4.0):
    """同じ(N,N)の有限実数配列を読む。指定振幅範囲を検証し、補正しない。"""
    _validate_amplitude_max(amplitude_max)
    arrays = []
    for path in (amplitude_path, phase_path):
        array = np.load(Path(path), allow_pickle=False)
        if (array.ndim != 2 or array.shape[0] == 0 or array.shape[0] != array.shape[1]
                or not np.issubdtype(array.dtype, np.number) or np.iscomplexobj(array)
                or not np.isfinite(array).all()):
            raise ValueError(f'Expected a finite real square 2D hologram: {path}')
        arrays.append(array)
    amplitude, phase = arrays
    if amplitude.shape != phase.shape:
        raise ValueError('Hologram shapes differ')
    if np.any(amplitude < 0) or np.any(amplitude > amplitude_max):
        raise ValueError(f'Amplitude hologram must be within [0, {amplitude_max:g}]')
    tensors = tuple(torch.tensor(array, dtype=torch.float32, device=device) for array in arrays)
    if not all(torch.isfinite(tensor).all() for tensor in tensors):
        raise ValueError('Values cannot be represented as finite float32')
    return tensors


def random_wavefronts(count, size, generator, device, *, dtype=None):
    """CPU生成器から連続生成する、振幅1・画素ごとのランダム位相。"""
    phase = 2 * torch.pi * torch.rand((count, size, size), generator=generator, dtype=dtype)
    return torch.exp(1j * phase).to(device)


class RandomWavefrontReplay:
    """Generate and replay a training batch without retaining its wavefronts."""

    def __init__(self, count, size, generator):
        if count < 1:
            raise ValueError('wavefront count must be positive')
        self.count = count
        self.size = size
        self.generator = generator
        self.state = generator.get_state()
        self.advanced = False

    def __len__(self):
        return self.count

    def batches(self, batch_size, device):
        replay = torch.Generator(device='cpu')
        replay.set_state(self.state)
        for start in range(0, self.count, batch_size):
            count = min(batch_size, self.count - start)
            yield random_wavefronts(count, self.size, replay, device)
        if not self.advanced:
            self.generator.set_state(replay.get_state())
            self.advanced = True


class _TiledWavefront:
    """A fixed incident wave indexed by an aligned spatial tile."""

    dtype = torch.complex64

    def __init__(self, size, tile_size, seed, device, *, generate_on_device=False):
        self.shape = (size, size)
        self.tile_size = tile_size
        self.tiles_per_axis = size // tile_size
        self.device = device
        self.generation_device = device if generate_on_device else 'cpu'
        self.generator = torch.Generator(device=self.generation_device)
        generator = torch.Generator(device='cpu').manual_seed(seed)
        self.seeds = torch.randint(
            0, 2**32, (self.tiles_per_axis**2,), generator=generator,
        ).tolist()

    def __getitem__(self, window):
        row, column = window
        index = (row.start // self.tile_size) * self.tiles_per_axis + column.start // self.tile_size
        generator = self.generator.manual_seed(self.seeds[index])
        if self.generation_device == 'cpu':
            return random_wavefronts(1, self.tile_size, generator, self.device, dtype=torch.float32)[0]
        phase = 2 * torch.pi * torch.rand((self.tile_size, self.tile_size), generator=generator,
                                         device=self.generation_device, dtype=torch.float32)
        return torch.exp(1j * phase)


class RandomTiledWavefrontReplay(RandomWavefrontReplay):
    """Replay one seed per wave and regenerate its incident field tile by tile."""

    def __init__(self, count, size, generator, *, tile_size, generate_on_device=False):
        super().__init__(count, size, generator)
        if size < 1 or tile_size < 1 or size % tile_size:
            raise ValueError('tile_size must divide the field size')
        self.tile_size = tile_size
        self.generate_on_device = generate_on_device

    def batches(self, batch_size, device):
        if batch_size != 1:
            raise ValueError('Tile wavefront replay requires batch size one')
        replay = torch.Generator(device='cpu')
        replay.set_state(self.state)
        for seed in torch.randint(0, 2**32, (self.count,), generator=replay).tolist():
            yield (_TiledWavefront(self.size, self.tile_size, seed, device,
                                   generate_on_device=self.generate_on_device),)
        if not self.advanced:
            self.generator.set_state(replay.get_state())
            self.advanced = True


def projected_step(optimizer, amplitude, phase, *, amplitude_max=4.0):
    """Update once and project onto the configured amplitude and phase ranges."""
    _validate_amplitude_max(amplitude_max)
    optimizer.step()
    with torch.no_grad():
        amplitude.clamp_(0.0, amplitude_max)
    wrap_phase_in_place_(phase)


def _planes(value):
    return value if isinstance(value, dict) else {'Z1': value}


def screen_mse_terms(prediction, target, origin=None, *, scale=1.0):
    """損失とdL/dI。パッチ外は除外し、分母は常に予測画素数。"""
    if origin is None:
        if prediction.shape != target.shape:
            raise ValueError('Target and prediction shapes differ')
        difference = prediction - target
    else:
        top, left = origin
        height, width = prediction.shape
        bottom, right = min(target.shape[0], top + height), min(target.shape[1], left + width)
        first_row, first_col = max(0, top), max(0, left)
        if first_row >= bottom or first_col >= right:
            raise ValueError('Patch must overlap target')
        difference = torch.zeros_like(prediction)
        rows, cols = slice(first_row - top, bottom - top), slice(first_col - left, right - left)
        difference[rows, cols] = prediction[rows, cols] - target[first_row:bottom, first_col:right]
    return scale * difference.square().mean(), scale * 2 * difference / prediction.numel()


def incoherent_mse_backward(model, amplitude, phase, target, wavefronts, batch_size=1,
                            *, patches=None, loss_scales=None):
    """同じ波面・パッチを2回伝播し平均強度MSEの勾配を蓄積。面別損失は和。"""
    if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size < 1:
        raise ValueError('batch_size must be a positive integer')
    if isinstance(wavefronts, torch.Tensor) and (wavefronts.ndim != 3 or len(wavefronts) < 1):
        raise ValueError('wavefronts must have shape (M,N,N), M > 0')
    count = len(wavefronts)
    targets, total, tensor_output = _planes(target), None, None
    streamed = None
    if (type(model) is IncoherentMultiPlane and batch_size == 1
            and amplitude.is_leaf and phase.is_leaf
            and amplitude.requires_grad and phase.requires_grad
            and amplitude.dtype == phase.dtype and amplitude.dtype in (torch.float32, torch.float64)):
        streamed = StreamedIncoherentPatches.for_model(model, patches)
    if streamed is not None and (amplitude.shape != model.shape or phase.shape != model.shape):
        raise ValueError(f'amplitude and phase must have shape {model.shape}')

    tiled_wavefronts = isinstance(wavefronts, RandomTiledWavefrontReplay)
    if tiled_wavefronts and (streamed is None or wavefronts.tile_size != streamed.zh.tile_size):
        raise ValueError('Tile wavefront replay requires the streamed phase-plane path and matching tiles')

    def predict(batch):
        if streamed is not None:
            if tiled_wavefronts:
                if batch[0].shape != model.shape:
                    raise ValueError('Wavefront and hologram sizes differ')
                return streamed.intensities(amplitude, phase, batch[0])
            if batch.shape[-2:] != model.shape or not batch.is_complex():
                raise ValueError('Expected complex wavefronts at the configured field size')
            return streamed.intensities(amplitude, phase, batch[0])
        return (model(amplitude, phase, batch, patches=patches) if patches
                else model(amplitude, phase, batch))

    def batches():
        if isinstance(wavefronts, RandomWavefrontReplay):
            yield from wavefronts.batches(batch_size, amplitude.device)
        else:
            for start in range(0, count, batch_size):
                yield wavefronts[start:start + batch_size].to(amplitude.device)

    with torch.no_grad():
        for batch in batches():
            result = predict(batch)
            tensor_output = not isinstance(result, dict)
            predicted = _planes(result)
            if set(predicted) != set(targets):
                raise ValueError('Prediction and target screen names differ')
            if total is None:
                total = {label: torch.zeros_like(value) for label, value in predicted.items()}
            for label, value in predicted.items():
                total[label] += value * (len(batch) / count)
            del batch, result, predicted, value
        losses, residuals = {}, {}
        for label, value in total.items():
            losses[label], residuals[label] = screen_mse_terms(
                value, targets[label], (patches or {}).get(label),
                scale=(loss_scales or {}).get(label, 1.0))
        loss = sum(losses.values())
        if not torch.isfinite(loss):
            raise RuntimeError('Non-finite incoherent MSE')
    for batch in batches():
        if streamed is not None:
            streamed.accumulate(amplitude, phase, batch[0], residuals, count)
            del batch
            continue
        predicted = _planes(predict(batch))
        surrogate = sum((predicted[label] * residual).sum()
                        for label, residual in residuals.items()) * (len(batch) / count)
        surrogate.backward()
        del batch, predicted, surrogate
    return loss, total['Z1'] if tensor_output else total


@torch.no_grad()
def evaluate(model, amplitude, phase, count, batch_size, seed, *, progress=None):
    """全スクリーンに共通の評価波面を使う。学習用乱数の状態は変えない。"""
    if count <= 0 or batch_size <= 0:
        raise ValueError('count and batch_size must be positive')
    generator = torch.Generator(device='cpu').manual_seed(seed)
    total, tensor_output = None, None
    for start in range(0, count, batch_size):
        current = min(batch_size, count - start)
        waves = random_wavefronts(current, amplitude.shape[0], generator, amplitude.device)
        result = model(amplitude, phase, waves)
        tensor_output = not isinstance(result, dict)
        if total is None:
            total = {label: torch.zeros_like(value) for label, value in _planes(result).items()}
        for label, value in _planes(result).items():
            total[label] += current * value
        if progress is not None:
            progress(start + current, count)
    averaged = {label: value / count for label, value in total.items()}
    return averaged['Z1'] if tensor_output else averaged


def random_wavefronts_on_device(count, n, generator, device):
    return torch.exp(2j*torch.pi*torch.rand((count,n,n),generator=generator,device=device))


@torch.no_grad()
def evaluate_reference_waves(model, params, reference_waves, target, *, batch_size=30):
    prediction=target.new_zeros(target.shape)
    for batch in reference_waves.split(batch_size):
        prediction.add_(model(*params, batch),alpha=len(batch)/len(reference_waves))
    mse=(prediction-target).square().mean()
    if not torch.isfinite(mse):
        raise RuntimeError("Evaluation MSE is nonfinite")
    return prediction,mse.item()


def make_asm_incoherent_model(size, device, *, wavelength, pitch, zh, z1):
    cfg = SimpleNamespace(nx=size, ny=size, lambdas=wavelength)
    ph = AngularSpectrum(cfg, zh, pitch, pitch, pad_factor=2, transfer_phase_dtype=torch.float32)
    p1 = AngularSpectrum(cfg, z1, pitch, pitch, pad_factor=2, transfer_phase_dtype=torch.float32)
    return IncoherentTwoHologram(size, wavelength, pitch, zh, z1, ph=ph, p1=p1).to(device)
