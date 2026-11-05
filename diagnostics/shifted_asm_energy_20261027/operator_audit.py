"""Hold the tile FFT at 128x128 while testing alternative causes.

The spatial-kernel operator is a diagnostic reference: its kernels are sampled
from ONE global discrete ASM impulse response. It is not a memory-optimized
production replacement. No original scripts or experiment outputs are edited.
"""
from pathlib import Path
import json
import math
import sys
import torch
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from optics.shifted_asm import shifted_asm_frequency_grid, shifted_asm_bandlimit_mask, tiled_shifted_asm
from optics.shifted_asm_patch import propagate_to_patch

T, N, M, PITCH, WL, Z = 64, 256, 128, 1e-5, 633e-9, .03
KW = dict(wavelength=WL, z=Z, pitch=PITCH)
COORDS = [(r*T,c*T) for r in range(N//T) for c in range(N//T)]


def split(u):
    return u.reshape(4,T,4,T).permute(0,2,1,3).reshape(16,T,T)


def assemble(u):
    return u.reshape(4,4,T,T).permute(0,2,1,3).reshape(N,N)


def embed(u):
    return torch.nn.functional.pad(u, (32,32,32,32))


def norm2(u):
    return float(u.abs().square().sum())


class BlockOperator:
    def __init__(self, kernel_factory, output_coords=COORDS):
        self.coords = output_coords
        unique = {}
        pairs = []
        for ox,oy in output_coords:
            row = []
            for ix,iy in COORDS:
                key = (ox-ix,oy-iy)
                if key not in unique:
                    unique[key] = kernel_factory(*key)
                row.append(unique[key])
            pairs.append(torch.stack(row))
        self.h = torch.stack(pairs)

    def apply(self, u):
        spectra = torch.fft.fft2(embed(split(u)))
        s = torch.einsum("oixy,ixy->oxy", self.h, spectra)
        tiles = torch.fft.ifft2(s)[:,32:96,32:96]
        return assemble(tiles) if len(self.coords)==16 else tiles[0]

    def adjoint(self, u):
        spectra = torch.fft.fft2(embed(split(u)))
        s = torch.einsum("oixy,oxy->ixy", self.h.conj(), spectra)
        return assemble(torch.fft.ifft2(s)[:,32:96,32:96])

    def contributions(self, u):
        spectra = torch.fft.fft2(embed(split(u)))
        return torch.fft.ifft2(self.h*spectra[None])[:,:,32:96,32:96]


FX,FY = shifted_asm_frequency_grid(M,PITCH)
FZ = (WL**-2-FX**2-FY**2).sqrt()


def spectral_factory(mode="original"):
    def factory(dx,dy):
        sx,sy = dx*PITCH,dy*PITCH
        h = torch.exp(2j*math.pi*(Z*FZ+sx*FX+sy*FY))
        mask = shifted_asm_bandlimit_mask(FX,FY,shift_x=sx,shift_y=sy,**KW).double()
        if mode != "original":
            for f,s in [(FX,sx),(FY,sy)]:
                edge = torch.isclose((s-Z*f/FZ).abs(),torch.tensor(M*PITCH/2,dtype=torch.float64),rtol=0,atol=1e-14)
                mask *= torch.where(edge, .5 if mode=="half" else 0., 1.)
        return h*mask
    return factory


def reference_factory(global_size=1024):
    fx,fy = shifted_asm_frequency_grid(global_size,PITCH)
    h = torch.fft.ifft2(torch.exp(2j*math.pi*Z*(WL**-2-fx**2-fy**2).sqrt()))
    q = torch.arange(M)
    lag = torch.where(q<T,q,q-M)
    def factory(dx,dy):
        kernel = h[(dx+lag[:,None])%global_size,(dy+lag[None,:])%global_size].clone()
        # +/-64 cannot occur as a difference of two local indices in [0,63].
        kernel[T,:] = 0
        kernel[:,T] = 0
        return torch.fft.fft2(kernel)
    def propagate(u):
        off = (global_size-N)//2
        p = torch.nn.functional.pad(u,(off,off,off,off))
        return torch.fft.ifft2(torch.fft.fft2(p)*torch.fft.fft2(h))[off:off+N,off:off+N]
    return factory,propagate


def project_no_zero_lines(u):
    tiles = split(u)
    tiles = tiles-tiles.mean(-1,keepdim=True)-tiles.mean(-2,keepdim=True)+tiles.mean((-2,-1),keepdim=True)
    return assemble(tiles)


def power_gain(op, projection=None, iterations=30):
    torch.manual_seed(731)
    u = torch.randn((N,N),dtype=torch.complex128)
    for _ in range(iterations):
        if projection:
            u = projection(u)
        u /= torch.linalg.vector_norm(u)
        v = op.adjoint(op.apply(u))
        u = projection(v) if projection else v
    u /= torch.linalg.vector_norm(u)
    return norm2(op.apply(u)), u


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    torch.manual_seed(42)
    cases = {"flat":torch.ones((N,N),dtype=torch.complex128)}
    cases["random_phase"] = torch.exp(2j*math.pi*torch.rand((N,N),dtype=torch.float64))
    for name in ["fixed","random"]:
        folder = ROOT/"outputs"/f"inverseAwithtile_{name}_patch"
        a = float(np.load(folder/"optimized_amplitude.npy").item())
        cases[name] = a*torch.exp(1j*torch.tensor(np.load(folder/"phase_hologram.npy"),dtype=torch.float64))
    op = BlockOperator(spectral_factory())
    factory,full_asm = reference_factory()
    common = BlockOperator(factory)
    results = {"tile_fft_size":M,"reference_global_size":1024,"comparison":[],"interference":[],"plane_waves":[]}
    for name,u in cases.items():
        a,b,c = op.apply(u),common.apply(u),full_asm(u)
        row = dict(case=name, production_energy_ratio=norm2(a)/norm2(u),
                   common_kernel_energy_ratio=norm2(b)/norm2(u),
                   common_vs_full_relative_error=float(torch.linalg.vector_norm(b-c)/torch.linalg.vector_norm(c)))
        results["comparison"].append(row)
        print(row,flush=True)
        if name=="flat":
            actual=tiled_shifted_asm(u,tile_size=T,**KW)
            results["cached_vs_production_relative_error"]=float(torch.linalg.vector_norm(a-actual)/torch.linalg.vector_norm(actual))
        for label,p in [("original",op),("common_kernel",common)]:
            contrib=p.contributions(u)
            diag=norm2(contrib)
            total=norm2(contrib.sum(1))
            ein=norm2(u)
            single_ratios=(contrib.abs().square().sum((0,2,3))/split(u).abs().square().sum((1,2))).tolist()
            results["interference"].append(dict(case=name,method=label,
                                               diagonal_over_ein=diag/ein,cross_over_ein=(total-diag)/ein,
                                               total_over_ein=total/ein,single_source_tile_energy_ratios=single_ratios))

    # A physical shift-invariant operator assigns the same kernel value to
    # the same pixel displacement, whether the points cross a tile boundary.
    h0 = torch.fft.ifft2(spectral_factory()(0,0))
    h64 = torch.fft.ifft2(spectral_factory()(64,0))
    hc0 = torch.fft.ifft2(factory(0,0))
    hc64 = torch.fft.ifft2(factory(64,0))
    for d in [1,8,16,32,63]:
        a,b=h0[d,0],h64[(d-64)%M,0]
        results.setdefault("same_displacement_kernel",[]).append(dict(displacement_pixels=[d,0],
            same_tile_kernel=[a.real.item(),a.imag.item()],cross_tile_kernel=[b.real.item(),b.imag.item()],
            kernel_relative_disagreement=float((a-b).abs()/a.abs()),
            common_kernel_absolute_disagreement=float((hc0[d,0]-hc64[(d-64)%M,0]).abs())))
    ua=torch.zeros((N,N),dtype=torch.complex128); ua[63,96]=1
    ub=torch.zeros_like(ua); ub[64,96]=1
    for name,p in [("original",op),("common_kernel",common)]:
        a,b=p.apply(ua),p.apply(ub)
        results.setdefault("one_pixel_translation",[]).append(dict(method=name,
            relative_field_difference=float(torch.linalg.vector_norm(b[1:]-a[:-1])/torch.linalg.vector_norm(a[:-1])),
            detector_displacement_1_intensities=[a[64,96].abs().square().item(),b[65,96].abs().square().item()]))

    # No change to FFT size or zero padding. Only the definition of kernels changes.
    for pos in [(64,64),(65,65),(96,96)]:
        p = BlockOperator(factory,[pos]).apply(cases["random"])
        ref=full_asm(cases["random"])[pos[0]:pos[0]+T,pos[1]:pos[1]+T]
        results.setdefault("common_kernel_patches",[]).append(dict(origin=pos,relative_field_error=float(torch.linalg.vector_norm(p-ref)/torch.linalg.vector_norm(ref))))

    x,y = torch.meshgrid(torch.arange(N,dtype=torch.float64)*PITCH,torch.arange(N,dtype=torch.float64)*PITCH,indexing="ij")
    half = BlockOperator(spectral_factory("half"))
    strict = BlockOperator(spectral_factory("strict"))
    for f in [0.,100.,400.,781.25,1000.,2000.,5000.,10000.,20000.,30000.,40000.]:
        u=torch.exp(2j*math.pi*(f*x+.37*f*y))
        results["plane_waves"].append(dict(fx=f,fy=.37*f,original_gain=norm2(op.apply(u))/norm2(u),
                                           half_boundary_gain=norm2(half.apply(u))/norm2(u),
                                           common_kernel_gain=norm2(common.apply(u))/norm2(u)))
    for label,p in [("original",op),("half",half),("strict",strict),("common_kernel",common)]:
        gain,u = power_gain(p)
        proj_gain,v=power_gain(p,project_no_zero_lines)
        results.setdefault("power_iteration",[]).append(dict(method=label,iterations=30,unconstrained_energy_gain=gain,
                                                               zero_lines_removed_energy_gain=proj_gain,
                                                               zero_lines_removed_residual=float((split(v).sum(-1).abs().max()+split(v).sum(-2).abs().max()))))
        np.save(OUT/f"power_vector_{label}.npy",u.numpy())
        np.save(OUT/f"power_vector_no_zero_lines_{label}.npy",v.numpy())
        print(results["power_iteration"][-1],flush=True)

    v=torch.tensor(np.load(OUT/"power_vector_no_zero_lines_original.npy"))
    actual=tiled_shifted_asm(v,tile_size=T,**KW)
    results["no_boundary_input_production_check"]={"energy_ratio":norm2(actual)/norm2(v),
        "original_half_field_difference":float(torch.linalg.vector_norm(op.apply(v)-half.apply(v))),
        "original_strict_field_difference":float(torch.linalg.vector_norm(op.apply(v)-strict.apply(v)))}

    # Reweight tile contributions by a relative phase to separate pair norms
    # from erroneous coherent interference.
    for name in ["flat","random"]:
        u=cases[name]
        tilephase=2*math.pi*torch.rand((16,1,1),dtype=torch.float64)
        phased=assemble(split(u)*torch.exp(1j*tilephase))
        results.setdefault("relative_tile_phase",[]).append(dict(case=name,
             original_gain=norm2(op.apply(u))/norm2(u),randomized_tile_phase_gain=norm2(op.apply(phased))/norm2(phased),
             common_kernel_randomized_gain=norm2(common.apply(phased))/norm2(phased)))
    (OUT/"operator_results.json").write_text(json.dumps(results,indent=2),encoding="utf-8")
    print("Saved operator_results.json",flush=True)


if __name__=="__main__":
    main()
