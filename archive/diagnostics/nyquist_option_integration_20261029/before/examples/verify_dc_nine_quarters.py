"""Prespecified DC-addition and uniform-field brightness experiments.

Run: .venv/bin/python examples/verify_dc_nine_quarters.py

The production shifted BL-ASM is retained. The old inclusive boundary is
reproduced only by a process-local override, restored after each model build.
Local DC contributions are diagnostic components of the actual padded input,
not a replacement input or a replacement propagation algorithm.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace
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
from optics.propagation import AngularSpectrum

PLAN_PATH = ROOT / "diagnostics/dc_nine_quarters_20261028/experiment_plan.json"
COLORS = {"full_ASM": "#145DA0", "inclusive": "#B33D33", "half_weight": "#0F766E"}
LABELS = {"full_ASM": "Full ASM", "inclusive": "従来：境界1", "half_weight": "修正後：境界1/2"}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def relative_error(value, reference):
    return float(torch.linalg.vector_norm(value-reference) /
                 torch.linalg.vector_norm(reference).clamp_min(1e-20))


def inclusive_mask(fx, fy, **kw):
    rad = kw["wavelength"]**-2 - fx.square() - fy.square()
    valid = rad > 0
    fz = torch.where(valid, rad.clamp(min=0).sqrt(), torch.ones_like(rad))
    gx = kw["shift_x"] - kw["z"] * fx/fz
    gy = kw["shift_y"] - kw["z"] * fy/fz
    bound = fx.shape[0]*kw["pitch"]/2
    return valid & (gx.abs() <= bound) & (gy.abs() <= bound)


def output_tiles_to_plane(tiles, ntiles, tile_size):
    return (tiles.reshape(ntiles, ntiles, tile_size, tile_size)
            .permute(0, 2, 1, 3).reshape(ntiles*tile_size, ntiles*tile_size))


def full_asm(field, z, p):
    n = p["field_size"]
    cfg = SimpleNamespace(nx=n, ny=n, lambdas=p["wavelength_metres"])
    model = AngularSpectrum(cfg, z, p["pitch_metres"], p["pitch_metres"],
                            pad_factor=p["full_pad_factor"])
    output = model(field)
    m = n*p["full_pad_factor"]
    offset = (m-n)//2
    padded = field.new_zeros((m, m))
    padded[offset:offset+n, offset:offset+n] = field
    spectrum = torch.fft.fft2(padded)
    propagated = torch.fft.ifft2(spectrum*model.otf)
    torch.testing.assert_close(output, propagated[offset:offset+n, offset:offset+n])
    torch.testing.assert_close(propagated.abs().square().sum(), field.abs().square().sum(),
                               rtol=2e-6, atol=0.01)
    fx, fy = shifted.shifted_asm_frequency_grid(m, p["pitch_metres"])
    fz = (p["wavelength_metres"]**-2-fx.square()-fy.square()).clamp(min=0).sqrt()
    h64 = torch.exp(2j*math.pi*z*fz).to(field.dtype)
    control = torch.fft.ifft2(spectrum*h64)[offset:offset+n, offset:offset+n]
    return output, control, propagated


def measure(field, reference, selected, input_energy):
    intensity = field.abs().square()
    ref_intensity = reference.abs().square()
    return dict(output_input_energy=float(intensity.sum()/input_energy),
                mean_intensity=float(intensity.mean()),
                selected_tile_mean_intensity=float(intensity[selected].mean()),
                selected_tile_min_intensity=float(intensity[selected].min()),
                selected_tile_max_intensity=float(intensity[selected].max()),
                selected_tile_intensity_relative_error=relative_error(intensity[selected], ref_intensity[selected]),
                selected_tile_field_relative_error=relative_error(field[selected], reference[selected]),
                field_relative_error=relative_error(field, reference),
                intensity_relative_error=relative_error(intensity, ref_intensity))


def inspect_dc(model, field, z, p, plan, rule, folder):
    t, n = p["tile_size"], p["field_size"]
    m, nt = t*p["tile_pad_factor"], n//t
    out_row, out_col = p["selected_output_tile_zero_based"]
    target = out_row*nt+out_col
    tile = field[:t, :t]
    padded, offset = shifted.center_pad_shifted_asm_tile(tile, p["tile_pad_factor"])
    spectrum = torch.fft.fft2(padded)
    assert abs(complex(spectrum[0, 0])-plan["experiment_1"]["local_fft_dc"]) < 1e-6
    h = model.transfer_functions[target]
    repeated_spectrum = spectrum.expand(nt*nt, -1, -1)
    dc_spectrum = torch.zeros_like(repeated_spectrum)
    dc_spectrum[:, 0, 0] = repeated_spectrum[:, 0, 0]
    rest_spectrum = repeated_spectrum-dc_spectrum
    crop = (slice(None), slice(offset, offset+t), slice(offset, offset+t))
    # Independent inverse transforms, then coherent addition over source tiles.
    dc_fields = torch.fft.ifft2(dc_spectrum*h)[crop]
    rest_fields = torch.fft.ifft2(rest_spectrum*h)[crop]
    all_fields = torch.fft.ifft2(repeated_spectrum*h)[crop]
    dc_sum, rest_sum, all_sum = dc_fields.sum(0), rest_fields.sum(0), all_fields.sum(0)
    torch.testing.assert_close(dc_sum+rest_sum, all_sum, rtol=2e-5, atol=3e-6)

    common_phase = torch.exp(torch.tensor(2j*math.pi*z/p["wavelength_metres"], dtype=torch.complex128))
    actual_coefficients = dc_fields[:, 0, 0].to(torch.complex128)/common_phase
    axis = torch.tensor([1., 1., 1., 0.] if rule == "inclusive" else [.5, 1., .5, 0.], dtype=torch.float64)
    expected_weights = axis[:, None]*axis[None, :]
    expected_coefficients = expected_weights/4
    measured_weights = h[:, 0, 0].abs().reshape(nt, nt).double()
    coefficient_matrix = actual_coefficients.reshape(nt, nt)
    expected = plan["experiment_1"][rule]
    tol = plan["experiment_1"]["absolute_tolerance"]
    amplitude = float(dc_sum.abs().mean())
    intensity = float(dc_sum.abs().square().mean())
    weight_sum = float(measured_weights.sum())
    differences = dict(
        weights_max_abs_error=float((measured_weights-expected_weights).abs().max()),
        dc_coefficient_max_abs_error=float((coefficient_matrix-expected_coefficients).abs().max()),
        weight_sum_abs_error=abs(weight_sum-expected["dc_weight_sum"]),
        dc_amplitude_abs_error=abs(amplitude-expected["dc_amplitude"]),
        dc_intensity_abs_error=abs(intensity-expected["dc_only_intensity"]))
    passed = all(v <= tol for v in differences.values())
    assert passed, (rule, z, differences)

    # Verify the unchanged public pair propagator, including all input tiles.
    pair_sum = torch.zeros_like(tile)
    for row in range(nt):
        for col in range(nt):
            pair_sum += shifted.shifted_asm_tile(
                field[row*t:(row+1)*t, col*t:(col+1)*t],
                wavelength=p["wavelength_metres"], z=z, pitch=p["pitch_metres"],
                shift_x=(out_row-row)*t*p["pitch_metres"],
                shift_y=(out_col-col)*t*p["pitch_metres"],
                pad_factor=p["tile_pad_factor"], bandlimit=True)
    torch.testing.assert_close(pair_sum, all_sum, rtol=2e-5, atol=3e-6)
    non_dc_power = float(rest_sum.abs().square().mean())
    cross = float((2*(dc_sum.conj()*rest_sum).real).mean())
    total_intensity = float(all_sum.abs().square().mean())
    assert abs(intensity+non_dc_power+cross-total_intensity) < 3e-6
    result = dict(dc_weight_sum=weight_sum, dc_amplitude=amplitude,
                  dc_only_mean_intensity=intensity,
                  dc_coefficients_real=coefficient_matrix.real.tolist(),
                  dc_coefficients_imag=coefficient_matrix.imag.tolist(),
                  dc_weights=measured_weights.tolist(), differences=differences,
                  exact_prediction_passed=passed,
                  non_dc_mean_intensity=non_dc_power,
                  dc_non_dc_mean_interference=cross,
                  all_frequency_mean_intensity=total_intensity,
                  reconstruction_max_absolute_error=float((dc_sum+rest_sum-all_sum).abs().max()),
                  public_pair_sum_max_absolute_error=float((pair_sum-all_sum).abs().max()))
    np.save(folder/f"{rule}_selected_dc_field.npy", dc_sum.numpy())
    np.save(folder/f"{rule}_selected_non_dc_field.npy", rest_sum.numpy())
    np.save(folder/f"{rule}_dc_weights.npy", measured_weights.numpy())
    with (folder/f"{rule}_dc_per_input_tile.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["input_row", "input_column", "dc_weight", "dc_coefficient_real_after_removing_common_phase", "dc_coefficient_imag_after_removing_common_phase"])
        for row in range(nt):
            for col in range(nt):
                writer.writerow([row, col, measured_weights[row, col].item(),
                                 coefficient_matrix[row, col].real.item(), coefficient_matrix[row, col].imag.item()])
    return result, all_sum


def figures(out, cases, p):
    font_path = Path("/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc")
    if font_path.exists():
        font_manager.fontManager.addfont(str(font_path))
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(font_path)).get_name()
    plt.rcParams.update({"font.size": 12, "axes.unicode_minus": False})
    first = cases[0]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.3), layout="constrained")
    for ax, rule in zip(axes, p["boundary_rules"]):
        a = np.array(first["experiment_1"][rule]["dc_weights"])
        im = ax.imshow(a, cmap="Blues", vmin=0, vmax=1)
        for (r, c), val in np.ndenumerate(a):
            ax.text(c, r, f"{val:g}", ha="center", va="center", color="white" if val > .6 else "#17212B", fontsize=17)
        ax.set(xticks=range(4), yticks=range(4), xlabel="入力タイル 列", ylabel="入力タイル 行", title=f"{LABELS[rule]}\nDCの重み合計 = {a.sum():g}")
    fig.suptitle("実験1：同じ出力タイル(1,1)に届くDCの重み")
    fig.savefig(out/"experiment1_dc_weights.png", dpi=180); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), layout="constrained")
    rules = p["boundary_rules"]
    for ax, key, title, predicted in zip(axes, ("dc_amplitude", "dc_only_mean_intensity"),
                                        ("合成DCの振幅", "DCだけの強度"), ((2.25, 1), (5.0625, 1))):
        values = [first["experiment_1"][r][key] for r in rules]
        ax.bar(range(2), values, color=[COLORS[r] for r in rules], width=.55)
        ax.scatter(range(2), predicted, facecolor="none", edgecolor="black", s=100, zorder=4, label="事前予測")
        for i, v in enumerate(values): ax.text(i, v+.04, f"{v:.6f}", ha="center", fontsize=13)
        ax.set(xticks=range(2), xticklabels=[LABELS[r] for r in rules], title=title, ylim=(0, max(predicted)*1.2))
        ax.legend(); ax.grid(axis="y", alpha=.2)
    fig.suptitle("実験1：実測値と厳密な事前予測（z = 3 cm）")
    fig.savefig(out/"experiment1_dc_prediction.png", dpi=180); plt.close(fig)

    t = p["tile_size"]; row, col = p["selected_output_tile_zero_based"]
    for case in cases:
        folder = out/case["folder"]
        modes = ("full_ASM", "inclusive", "half_weight")
        data = {mode: np.load(folder/f"{mode}_intensity.npy") for mode in modes}
        fig, axes = plt.subplots(1, 3, figsize=(12, 4.6), layout="constrained")
        for ax, mode in zip(axes, modes):
            im = ax.imshow(data[mode], cmap="gray", vmin=0, vmax=6)
            ax.plot([col*t-.5,(col+1)*t-.5,(col+1)*t-.5,col*t-.5,col*t-.5],
                    [row*t-.5,row*t-.5,(row+1)*t-.5,(row+1)*t-.5,row*t-.5], color="#3399FF", lw=1)
            ax.set_title(f"{LABELS[mode]}\nタイル(1,1)平均 {case['methods'][mode]['selected_tile_mean_intensity']:.6f}")
            ax.set(xlabel="列 [pixel]", ylabel="行 [pixel]")
        fig.colorbar(im, ax=axes, shrink=.75, label="強度（全距離・全方式共通 0〜6）")
        fig.suptitle(f"実験2：全周波数の出力（z = {case['z_metres']*100:g} cm）")
        fig.savefig(folder/"experiment2_intensity.png", dpi=180); plt.close(fig)

        fig, ax = plt.subplots(figsize=(10, 4), layout="constrained")
        line_row = row*t+t//2
        for mode in modes: ax.plot(data[mode][line_row], color=COLORS[mode], label=LABELS[mode], lw=1.4)
        ax.axhline(5.0625, ls=":", color=COLORS["inclusive"], alpha=.6)
        ax.axhline(1, ls=":", color=COLORS["half_weight"], alpha=.6)
        ax.axvspan(col*t, (col+1)*t, color="#145DA0", alpha=.07, label="評価タイルの範囲")
        ax.set(xlabel="列 [pixel]", ylabel="強度", ylim=(0, 6), title=f"行{line_row}の強度断面（z = {case['z_metres']*100:g} cm）")
        ax.grid(alpha=.2); ax.legend(loc="upper right", ncols=2)
        fig.savefig(folder/"experiment2_cross_section.png", dpi=180); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), layout="constrained")
    ordered = sorted(cases, key=lambda c: c["z_metres"])
    distances = [c["z_metres"]*100 for c in ordered]
    for mode in ("full_ASM", "inclusive", "half_weight"):
        axes[0].plot(distances, [c["methods"][mode]["selected_tile_mean_intensity"] for c in ordered], "o-", color=COLORS[mode], label=LABELS[mode])
        axes[1].plot(distances, [c["methods"][mode]["output_input_energy"] for c in ordered], "o-", color=COLORS[mode], label=LABELS[mode])
    axes[0].axhline(5.0625, color=COLORS["inclusive"], ls=":", alpha=.7)
    axes[0].axhline(1, color=COLORS["half_weight"], ls=":", alpha=.7)
    axes[1].axhline(1, color="#526170", ls=":")
    axes[0].set(title="中央タイルの明るさ", ylabel="タイル(1,1)の平均強度")
    axes[1].set(title="全出力面のエネルギー", ylabel="出力256²／入力256²エネルギー")
    for ax in axes: ax.set_xlabel("伝播距離 [cm]"); ax.grid(alpha=.2); ax.legend()
    fig.savefig(out/"experiment2_distance_summary.png", dpi=180); plt.close(fig)


def write_report(out, report):
    lines = ["# 一様入力によるDCの9/4倍の検証", "",
             "2つの実験を実装・実行した。実験1は全4距離で厳密なDC予測を確認した。実験2の近似的な明るさの判定結果は以下の表に示す。", "",
             "## 実行前の予測と条件", "",
             "入力256×256は全画素で複素振幅1。tile64、タイル内FFT128、Full ASM FFT512。λ=633 nm、pitch=10 μm。評価は0始まりの出力タイル(1,1)、行・列64:128。画像正規化なし。", "",
             "事前予測は `../../diagnostics/dc_nine_quarters_20261028/事前予測.md` と同フォルダの `experiment_plan.json`。一様入力3 cm付近の明るさは以前にも確認済み。今回は再現と寄与分解、追加距離2/4 cmを含む。", "",
             f"計画ファイルSHA256: `{report['plan_sha256']}`", "",
             "## 実験1：DCの複素振幅を加算", "",
             "局所FFTのDCは4096。逆FFT後の1入力タイルのDC振幅は1/4。共通伝播位相を保って16入力の寄与を加算し、出力(1,1)を評価。", "",
             "| 距離 | 方式 | 重み合計 | DC振幅 | DCだけの強度 | 予測判定 |", "|---|---|---:|---:|---:|---|"]
    for c in report["cases"]:
        for rule in report["parameters"]["boundary_rules"]:
            a = c["experiment_1"][rule]
            lines.append(f"| {c['z_metres']*100:g} cm | {LABELS[rule]} | {a['dc_weight_sum']:.6f} | {a['dc_amplitude']:.6f} | {a['dc_only_mean_intensity']:.6f} | {'一致' if a['exact_prediction_passed'] else '不一致'} |")
    lines += ["", "従来／修正後はDC振幅で2.25倍、DCだけの強度で5.0625倍。半重みでは9個の入力の重み合計が4になる。入力の個数自体を4個へ変更する処理ではない。", "",
              "![DC重み](experiment1_dc_weights.png)", "", "![DC予測と実測](experiment1_dc_prediction.png)", "",
              "## 実験2：全周波数の出力", "",
              "事前予測はFull約1、従来約5.0625、半重み約1。各予測への相対誤差1%以内と、半重みの平均強度がFullの相対1%以内を基準に固定した。", "",
              "| 距離 | Full平均 | 従来平均 | 半重み平均 | 半重み対Fullの平均差 | 明るさ判定 |", "|---|---:|---:|---:|---:|---|"]
    for c in report["cases"]:
        v = c["methods"]; check = c["experiment_2_prediction"]
        lines.append(f"| {c['z_metres']*100:g} cm | {v['full_ASM']['selected_tile_mean_intensity']:.6f} | {v['inclusive']['selected_tile_mean_intensity']:.6f} | {v['half_weight']['selected_tile_mean_intensity']:.6f} | {check['half_vs_full_mean_relative_difference']*100:.4f}% | {'一致' if check['passed'] else '不一致'} |")
    lines += ["", "![距離比較](experiment2_distance_summary.png)", "",
              "## 全体まで一致するか", "",
              "| 距離 | 方式 | 全出力／入力エネルギー | 全体の複素場相対誤差 | 評価タイルの強度相対誤差 |", "|---|---|---:|---:|---:|"]
    for c in report["cases"]:
        for mode, a in c["methods"].items():
            lines.append(f"| {c['z_metres']*100:g} cm | {LABELS[mode]} | {a['output_input_energy']:.6f} | {a['field_relative_error']*100:.3f}% | {a['selected_tile_intensity_relative_error']*100:.3f}% |")
    lines += ["", "平均の明るさが合っていても、複素場や画像全体の一致は別に評価する。有限開口の端と外側の回折、出力位置ごとの周波数制限の違いは残る。", "",
              "## DC以外の寄与と干渉", "",
              "各数値は評価タイル内の平均。強度は `|DC|² + |非DC|² + 2Re(DC*・非DC)` であり、DCと非DCの強度を足すだけではない。", "",
              "| 距離 | 方式 | DC強度 | 非DC強度 | 干渉項 | 合計強度 |", "|---|---|---:|---:|---:|---:|"]
    for c in report["cases"]:
        for rule, a in c["experiment_1"].items():
            lines.append(f"| {c['z_metres']*100:g} cm | {LABELS[rule]} | {a['dc_only_mean_intensity']:.8f} | {a['non_dc_mean_intensity']:.8f} | {a['dc_non_dc_mean_interference']:.8f} | {a['all_frequency_mean_intensity']:.8f} |")
    lines += ["", "## 結果の意味", "",
              "9/4倍は、同じ出力位置に届く複数入力の局所DC複素振幅を同位相で加算する条件で確認した。任意のSLMの全体エネルギーを一律に9/4倍、または5.0625倍とする法則ではない。", "",
              "以前の単一入力タイル実験では、この複数入力のDC加算を行っていない。そこで全体エネルギーがこの比にならないことは、今回の条件付きの予測への反証にならない。一方、半重み後も単一入力の出力エネルギーが入力を超えた点は、この修正だけでは解消しない誤差があることを示す。", "",
              "本実験のDCは各128×128 FFTの局所成分であり、512×512 Full ASMのDC1点とは同じ分解ではない。DCだけの出力をFull ASMの全再生像と直接同一視しない。", "",
              "## 再現と検証", "", "実行：プロジェクト直下で `.venv/bin/python examples/verify_dc_nine_quarters.py`。詳細な条件・予測判定・精度対照は `results.json`。各距離フォルダには場、強度、DC分解、入力タイル別のCSVを保存。", "",
              "検証：DC＋非DCの複素場再構成、個別shifted_asm_tile加算と一括モデルの一致、Full ASMの512×512全域のエネルギー保存、本体ソースSHA256不変を確認。従来境界の差替えは実験プロセス内だけで復元。本体コードの修正は行っていない。", ""]
    (out/"結果まとめ.md").write_text("\n".join(lines), encoding="utf-8")


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT/"outputs/verify_dc_nine_quarters")
    args = parser.parse_args()
    plan_bytes = PLAN_PATH.read_bytes()
    plan = json.loads(plan_bytes)
    p = plan["parameters"]
    started = datetime.now(timezone.utc).isoformat()
    out = args.output_dir.resolve(); out.mkdir(parents=True, exist_ok=True)
    (out/"experiment_plan_at_run.json").write_bytes(plan_bytes)
    source_files = [ROOT/"optics/shifted_asm.py", ROOT/"optics/propagation.py"]
    source_hashes = {str(f): sha256(f) for f in source_files}
    original_mask = shifted.shifted_asm_bandlimit_mask
    torch.set_num_threads(1)
    n, t = p["field_size"], p["tile_size"]
    row, col = p["selected_output_tile_zero_based"]
    selected = (slice(row*t, (row+1)*t), slice(col*t, (col+1)*t))
    field = torch.ones((n,n), dtype=torch.complex64)
    np.save(out/"input_field.npy", field.numpy())
    report = dict(started_at_utc=started, plan_path=str(PLAN_PATH),
                  plan_sha256=hashlib.sha256(plan_bytes).hexdigest(),
                  plan_mtime_before_run=PLAN_PATH.stat().st_mtime < datetime.fromisoformat(started).timestamp(),
                  parameters=p, production_source_sha256=source_hashes,
                  script_sha256=sha256(Path(__file__)), torch_version=torch.__version__, cases=[])
    assert report["plan_mtime_before_run"]
    for z in p["distances_metres"]:
        folder = out/f"z_{z:g}"; folder.mkdir(exist_ok=True)
        reference, control, padded = full_asm(field, z, p)
        fields = {"full_ASM": reference}
        case = dict(z_metres=z, folder=folder.name, experiment_1={})
        for rule in p["boundary_rules"]:
            context = nullcontext() if rule == "half_weight" else patch.object(shifted, "shifted_asm_bandlimit_mask", inclusive_mask)
            with context:
                model = shifted.TiledShiftedAngularSpectrum(field_size=n, tile_size=t,
                    wavelength=p["wavelength_metres"], z=z, pitch=p["pitch_metres"], pad_factor=p["tile_pad_factor"], bandlimit=True)
                fields[rule] = model(field)
                dc, target_field = inspect_dc(model, field, z, p, plan, rule, folder)
                torch.testing.assert_close(target_field, fields[rule][selected], rtol=2e-5, atol=3e-6)
                case["experiment_1"][rule] = dc
            assert shifted.shifted_asm_bandlimit_mask is original_mask
        case["methods"] = {mode: measure(v, reference, selected, n*n) for mode,v in fields.items()}
        prediction = plan["experiment_2"]["selected_tile_mean_intensity_predictions"]
        errors = {mode: abs(case["methods"][mode]["selected_tile_mean_intensity"]-value)/value for mode,value in prediction.items()}
        mean_difference = abs(case["methods"]["half_weight"]["selected_tile_mean_intensity"] / case["methods"]["full_ASM"]["selected_tile_mean_intensity"]-1)
        case["experiment_2_prediction"] = dict(relative_errors_to_prediction=errors,
            half_vs_full_mean_relative_difference=mean_difference,
            passed=all(e <= plan["experiment_2"]["relative_tolerance_to_prediction"] for e in errors.values()) and mean_difference <= plan["experiment_2"]["half_weight_selected_tile_mean_vs_full_relative_tolerance"])
        case["precision_control"] = dict(full_float64_phase=measure(control, reference, selected, n*n),
            full_padded_output_input_energy=float(padded.abs().square().sum()/(n*n)))
        for mode,v in fields.items():
            np.save(folder/f"{mode}_field.npy", v.numpy())
            np.save(folder/f"{mode}_intensity.npy", v.abs().square().numpy())
        np.save(folder/"full_float64_phase_field.npy", control.numpy())
        report["cases"].append(case)
        print(json.dumps(dict(z=z, dc_amplitudes={r:case["experiment_1"][r]["dc_amplitude"] for r in p["boundary_rules"]},
            central_means={m:v["selected_tile_mean_intensity"] for m,v in case["methods"].items()}, brightness_prediction_passed=case["experiment_2_prediction"]["passed"])), flush=True)
    assert PLAN_PATH.read_bytes() == plan_bytes
    assert {str(f): sha256(f) for f in source_files} == source_hashes
    assert shifted.shifted_asm_bandlimit_mask is original_mask
    report["production_sources_unchanged"] = True
    report["plan_unchanged"] = True
    report["all_exact_dc_predictions_passed"] = all(a["exact_prediction_passed"] for c in report["cases"] for a in c["experiment_1"].values())
    report["all_approximate_brightness_predictions_passed"] = all(c["experiment_2_prediction"]["passed"] for c in report["cases"])
    report["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    (out/"results.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    with (out/"summary.csv").open("w", newline="") as f:
        names = ["distance_cm", "method", *next(iter(report["cases"][0]["methods"].values())).keys()]
        writer = csv.DictWriter(f, fieldnames=names); writer.writeheader()
        for c in report["cases"]:
            for mode,value in c["methods"].items(): writer.writerow(dict(distance_cm=c["z_metres"]*100, method=mode, **value))
    figures(out, report["cases"], p)
    write_report(out, report)
    print(f"Completed: {out}", flush=True)


if __name__ == "__main__":
    main()
