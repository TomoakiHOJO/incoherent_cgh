"""Fold nine saved single-input outputs and compare with uniform-input tiles.

Run from the project root:
    .venv/bin/python examples/compare_nine_tile_fold.py

All nine 64x64 complex fields are added in the same local coordinates before
computing intensity. Existing experiment results and production code are read
without modification. The original global input phase is removed explicitly.
"""
from __future__ import annotations

from contextlib import nullcontext
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import optics.shifted_asm as shifted
from utils.optical_reference import inclusive_mask, full_asm, relative_error

SINGLE = ROOT/"outputs/compare_single_tile_constant_shifted_asm"
UNIFORM = ROOT/"outputs/verify_dc_nine_quarters"
OUTPUT = ROOT/"outputs/compare_nine_tile_fold"
MODES = ("full_ASM", "inclusive", "half_weight")
LABELS = {"full_ASM":"Full ASM", "inclusive":"従来：境界1", "half_weight":"修正後：境界1/2"}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def metrics(value, reference):
    a, b = value.abs().square(), reference.abs().square()
    return dict(field_relative_error=relative_error(value, reference),
                field_max_absolute_error=float((value-reference).abs().max()),
                intensity_relative_error=relative_error(a,b),
                intensity_mean_absolute_error=float((a-b).abs().mean()),
                intensity_max_absolute_error=float((a-b).abs().max()))


def figures(folder, arrays, distance):
    fig, axes = plt.subplots(3, 3, figsize=(11, 10), layout="constrained")
    for row, mode in enumerate(MODES):
        folded, uniform = arrays[mode]["folded"], arrays[mode]["uniform"]
        intensity_a, intensity_b = folded.abs().square().numpy(), uniform.abs().square().numpy()
        diff = np.abs(intensity_a-intensity_b)
        for col, values in enumerate((intensity_a,intensity_b,diff)):
            im = axes[row,col].imshow(values, cmap="magma" if col==2 else "gray", vmin=0,
                                       vmax=max(float(diff.max()),1e-8) if col==2 else 6)
            axes[row,col].set_xticks([]); axes[row,col].set_yticks([])
            if row==0: axes[row,col].set_title(("最初の出力9枚を複素振幅加算", "全面1の出力タイル(1,1)", "強度差の絶対値")[col], fontsize=13)
            if col==0: axes[row,col].set_ylabel(LABELS[mode], fontsize=14)
            if col<2: axes[row,col].set_xlabel(f"平均強度 {values.mean():.6f}")
            else: fig.colorbar(im, ax=axes[row,col], shrink=.85)
    fig.suptitle(f"単一入力の9出力を重ねた結果との比較（z = {distance*100:g} cm）\n左2列は全方式共通の強度0〜6。差の列は行ごとに別スケール", fontsize=15)
    fig.savefig(folder/"nine_fold_vs_uniform.png",dpi=180); plt.close(fig)

    fig, axes = plt.subplots(1,3,figsize=(13,4.2),layout="constrained")
    for ax,mode in zip(axes,MODES):
        for key,label,color in (("folded","最初の出力9枚の和","#B33D33"),("direct_nine","3×3入力の直接計算","#777777"),("uniform","全面1の出力(1,1)","#145DA0")):
            ax.plot(arrays[mode][key].abs().square().numpy()[32], label=label, color=color, lw=1.4, ls="--" if key=="direct_nine" else "-")
        ax.set(title=LABELS[mode],xlabel="タイル内の列 [pixel]",ylabel="強度")
        ax.grid(alpha=.2); ax.legend(fontsize=9)
    fig.suptitle(f"タイル内32行目の強度断面（z = {distance*100:g} cm、各図で縦軸範囲は異なる）")
    fig.savefig(folder/"cross_sections.png",dpi=180); plt.close(fig)


def report_text(report):
    lines=["# 単一入力の9出力タイルの和と、一様入力の出力(1,1)","",
           "## 計算前の予想","",
           "単一入力(1,1)から出力(a,b)へのshiftは(a−1,b−1)タイル。一方、入力(2−a,2−b)から出力(1,1)へのshiftも(a−1,b−1)。各入力タイルの中身が同じなら、局所64×64の出力複素場も一致する。したがって、出力(a,b)をa,b=0,1,2について足したものは、入力の左上3×3タイルだけを1にして出力(1,1)を計算したものと一致する。各配列の画素の反転は不要。","",
           "全面1は4×4=16入力タイル。残り7入力タイルの寄与があるため、9枚の和との厳密な一致までは予測しない。ただし評価出力に対する残り7入力の局所DCは帯域外なので、shifted ASMの差は非DC由来。","",
           "## 比較方法","",
           "最初の単一入力実験の保存済み複素場を読み、出力(0,0)〜(2,2)の9配列を同じ64×64座標で複素振幅加算してから二乗した。最初の入力は位相1 rad、一様入力は位相0なので、保存入力の複素振幅で割って共通位相と微小な振幅丸めをそろえた。強度配列を9個足す処理とは区別する。Full ASMも同じFFT512を維持して比較した。","",
           "## 保存済み9出力の和と3×3入力の直接計算","",
           "| 距離 | 方式 | 複素場の相対差 | 最大複素場差 |","|---|---|---:|---:|"]
    for case in report["cases"]:
        for mode,a in case["methods"].items():
            m=a["folded_vs_direct_nine"]
            lines.append(f"| {case['z_metres']*100:g} cm | {LABELS[mode]} | {m['field_relative_error']:.3e} | {m['field_max_absolute_error']:.3e} |")
    lines += ["","全方式で数値丸め程度の差に収まった。9枚の和と3×3入力の直接計算の一致を、複素場の相対許容差2×10^-5、絶対許容差3×10^-6で検証した。","",
              "## 全面1の出力(1,1)との比較","",
              "| 距離 | 方式 | 9枚の和の平均強度 | 全面1の平均強度 | 複素場の相対差 | 強度の相対差 |","|---|---|---:|---:|---:|---:|"]
    for case in report["cases"]:
        for mode,a in case["methods"].items():
            m=a["folded_vs_uniform"]
            lines.append(f"| {case['z_metres']*100:g} cm | {LABELS[mode]} | {a['folded_mean_intensity']:.6f} | {a['uniform_mean_intensity']:.6f} | {m['field_relative_error']*100:.4f}% | {m['intensity_relative_error']*100:.4f}% |")
    lines += ["","残り7入力タイルだけを点灯した直接計算が、この複素場の差を再現することも確認した。Full ASMの残り7入力寄与には、局所FFTの帯域境界という説明は適用しない。","",
              "![3cm比較](z_0.03/nine_fold_vs_uniform.png)","","![3cm断面](z_0.03/cross_sections.png)","",
              "## 強度を9個足した場合との違い","",
              "| 距離 | 方式 | 強度を9個足した平均 | 複素振幅を9個足して二乗した平均 | 干渉項の平均 |","|---|---|---:|---:|---:|"]
    for case in report["cases"]:
        for mode,a in case["methods"].items():
            lines.append(f"| {case['z_metres']*100:g} cm | {LABELS[mode]} | {a['incoherent_intensity_sum_mean']:.6f} | {a['folded_mean_intensity']:.6f} | {a['mean_interference']:.6f} |")
    lines += ["","強度を足す場合には入力間の干渉項がない。今回の同位相の一様入力は複素振幅を加算するので、単一入力の各出力強度の合計だけでは明るさを予測できない。","",
              "実装：`examples/compare_nine_tile_fold.py`。元の保存データと本体コードは変更していない。詳細な数値、残り7入力の寄与、入力ファイルのハッシュはresults.json。比較した配列も各距離フォルダにnpyで保存。",""]
    return "\n".join(lines)


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    OUTPUT.mkdir(parents=True,exist_ok=True)
    prediction=dict(recorded_at_utc=datetime.now(timezone.utc).isoformat(),
        exact_prediction="Nine saved output fields, coherently folded, equal output(1,1) for the top-left 3x3 input tiles set to one, after global input phase alignment.",
        not_predicted_exact="The 16-tile uniform input also includes the seven other input tiles.",
        distances_metres=[.03,.05], comparisons=list(MODES), field_rtol=2e-5, field_atol=3e-6)
    (OUTPUT/"prediction_before_run.json").write_text(json.dumps(prediction,indent=2),encoding="utf-8")
    single_report=json.loads((SINGLE/"results.json").read_text())
    uniform_report=json.loads((UNIFORM/"results.json").read_text())
    p=uniform_report["parameters"]
    assert p["selected_output_tile_zero_based"]==[1,1]
    assert p["field_size"]==single_report["parameters"]["n"]==256
    assert p["tile_size"]==single_report["parameters"]["tile_size"]==64
    assert p["wavelength_metres"]==single_report["parameters"]["wavelength_metres"]
    assert p["pitch_metres"]==single_report["parameters"]["pitch_metres"]
    hashes=uniform_report["production_source_sha256"]
    assert hashes==single_report["production_source_sha256"]
    assert all(digest(Path(name))==value for name,value in hashes.items())
    original_mask=shifted.shifted_asm_bandlimit_mask
    source_paths=[SINGLE/"results.json",UNIFORM/"results.json",SINGLE/"input_field.npy"]
    saved_input=torch.from_numpy(np.load(SINGLE/"input_field.npy"))
    amplitude=saved_input[96,96].item()
    t,n=64,256;selected=(slice(t,2*t),slice(t,2*t))
    all_input=torch.ones((n,n),dtype=torch.complex64)
    nine_input=torch.zeros_like(all_input);nine_input[:3*t,:3*t]=1
    other_input=all_input-nine_input
    report=dict(prediction=prediction,parameters=p,single_saved_input_complex_amplitude=[amplitude.real,amplitude.imag],
                phase_alignment="Divide saved single-input fields by the saved constant complex input amplitude.",
                cases=[],production_source_sha256=hashes)
    font_path=Path("/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc")
    if font_path.exists():
        font_manager.fontManager.addfont(str(font_path))
        plt.rcParams["font.family"]=font_manager.FontProperties(fname=str(font_path)).get_name()
    plt.rcParams["axes.unicode_minus"]=False
    for z in prediction["distances_metres"]:
        folder=OUTPUT/f"z_{z:g}";folder.mkdir(exist_ok=True)
        case=dict(z_metres=z,methods={});arrays={}
        full_nine=full_asm(nine_input,z,p)[0][selected]
        full_other=full_asm(other_input,z,p)[0][selected]
        for mode in MODES:
            single_path=SINGLE/f"z_{z:g}"/f"{mode}_field.npy"
            uniform_path=UNIFORM/f"z_{z:g}"/f"{mode}_field.npy"
            source_paths += [single_path,uniform_path]
            source=torch.from_numpy(np.load(single_path))/amplitude
            components=torch.stack([source[r*t:(r+1)*t,c*t:(c+1)*t] for r in range(3) for c in range(3)])
            folded=components.sum(0)
            incoherent=components.abs().square().sum(0)
            uniform=torch.from_numpy(np.load(uniform_path))[selected]
            if mode=="full_ASM":
                direct,other=full_nine,full_other
            else:
                context=nullcontext() if mode=="half_weight" else patch.object(shifted,"shifted_asm_bandlimit_mask",inclusive_mask)
                with context:
                    model=shifted.TiledShiftedAngularSpectrum(field_size=n,tile_size=t,
                        wavelength=p["wavelength_metres"],z=z,pitch=p["pitch_metres"],pad_factor=p["tile_pad_factor"],bandlimit=True)
                direct,other=model(nine_input)[selected],model(other_input)[selected]
                transfer_dc=model.transfer_functions[5,:,0,0]
                other_indices=[r*4+c for r in range(4) for c in range(4) if r==3 or c==3]
                assert torch.count_nonzero(transfer_dc[other_indices])==0
            torch.testing.assert_close(folded,direct,rtol=2e-5,atol=3e-6)
            torch.testing.assert_close(folded+other,uniform,rtol=2e-5,atol=3e-6)
            a=dict(folded_mean_intensity=float(folded.abs().square().mean()),
                uniform_mean_intensity=float(uniform.abs().square().mean()),
                direct_nine_mean_intensity=float(direct.abs().square().mean()),
                incoherent_intensity_sum_mean=float(incoherent.mean()),
                mean_interference=float((folded.abs().square()-incoherent).mean()),
                folded_vs_direct_nine=metrics(folded,direct),folded_vs_uniform=metrics(folded,uniform),
                remaining_seven_field_rms=float(other.abs().square().mean().sqrt()),
                remaining_seven_mean_intensity=float(other.abs().square().mean()),
                reconstruction_max_field_error=float((folded+other-uniform).abs().max()))
            case["methods"][mode]=a
            arrays[mode]=dict(folded=folded,uniform=uniform,direct_nine=direct)
            for name,value in dict(folded_nine_field=folded,direct_nine_input_field=direct,uniform_selected_field=uniform,
                                   remaining_seven_field=other,incoherent_intensity_sum=incoherent,
                                   nine_single_input_components=components).items():
                np.save(folder/f"{mode}_{name}.npy",value.numpy())
        figures(folder,arrays,z)
        report["cases"].append(case)
        print(json.dumps(case),flush=True)
    assert shifted.shifted_asm_bandlimit_mask is original_mask
    assert all(digest(Path(name))==value for name,value in hashes.items())
    report["source_data_sha256"]={str(path):digest(path) for path in source_paths}
    report["production_sources_unchanged"]=True
    (OUTPUT/"results.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    (OUTPUT/"結果まとめ.md").write_text(report_text(report),encoding="utf-8")
    print(f"Completed: {OUTPUT}",flush=True)


if __name__=="__main__":
    main()
