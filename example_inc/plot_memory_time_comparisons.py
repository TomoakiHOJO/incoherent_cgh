"""Standalone memory/time charts from matched coherent/incoherent runs."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib import font_manager
import numpy as np

RED = "#D95F5F"
GREEN = "#4A9D76"
BLUE = "#397DA9"
ORANGE = "#D69A52"
NS = (1024, 2048, 4096)
METHODS = ("asm_gpu", "shifted_gpu", "shifted_ssd")


def summarize(cases, scope):
    output = {}
    for case in cases:
        if case.get("status") != "completed":
            raise ValueError("Never plot an unsuccessful measurement as zero")
        c, iterations = case["config"], case["iterations"]
        if c["size"] not in NS or c["tile"] != 512:
            raise ValueError("These charts require N=1024/2048/4096 and T=512")
        if len(iterations) != 3 or case["metadata"]["warmups"] != 1:
            raise ValueError("Use one warmup and three measured updates")
        if c["wavefronts"] != (1 if scope == "coherent" else 30):
            raise ValueError("Use coherent illumination or 30 incoherent waves")
        # Show the actual median-total iteration's components. Taking medians
        # separately and adding them would not equal median(total time).
        representative = sorted(iterations, key=lambda x: x["total_ms"])[1]
        common = case["common_gpu_logical_bytes"]
        peak = max(row["peak_allocated_bytes"] for row in iterations)
        if peak < common:
            raise ValueError("The measured GPU peak cannot be below common resident state")
        s = representative["stages"]
        row = dict(scope=scope, n=c["size"], t=512, method=case["method"],
                   common_gpu_mib=common/2**20, other_gpu_mib=(peak-common)/2**20,
                   peak_gpu_mib=peak/2**20,
                   reserved_mib=max(x["peak_reserved_bytes"] for x in iterations)/2**20,
                   total_ms=representative["total_ms"],
                   min_ms=min(x["total_ms"] for x in iterations),
                   max_ms=max(x["total_ms"] for x in iterations),
                   forward_ms=s["forward"]["wall_ms"],
                   backward_ms=s["recompute_backward"]["wall_ms"],
                   adam_ms=s["moments"]["wall_ms"]+s["parameters"]["wall_ms"],
                   representative_iteration=representative["iteration"],
                   patch_origin=str(representative["origin"]),
                   common_logical_bytes=case["common_logical_bytes"],
                   wavefronts=c["wavefronts"],
                   random_region=case.get("execution_layout", {}).get("random_generation_region", c.get("region"))
                   if scope=="incoherent" else "N/A")
        output[(c["size"], case["method"])] = row
    if set(output) != {(n, method) for n in NS for method in METHODS}:
        raise ValueError("All nine method/size cases are required per illumination")
    return output


def draw(data, scope, methods, method_labels, kind, title):
    fig = plt.figure(figsize=(12, 7.5), facecolor="white")
    ax = fig.add_axes((.10, .25, .87, .56))
    fig.text(.10, .95, title, fontsize=20, weight="bold", color="black")
    fig.text(.10, .895,
             "T = 512 px  /  N = 1024, 2048, 4096  /  同じ観測パッチ・初期状態・更新手順",
             fontsize=12.5, color="black")
    x = np.arange(3)
    width, offset = .29, .18
    maximum = 0
    for index, (method, label) in enumerate(zip(methods, method_labels)):
        rows = [data[(n, method)] for n in NS]
        positions = x + (-offset if index == 0 else offset)
        if kind == "memory":
            components = [("common_gpu_mib", "共通状態（GPU上）", RED),
                          ("other_gpu_mib", "その他のGPUメモリ", GREEN)]
            divisor = 1
        else:
            components = [("forward_ms", "順伝播", BLUE),
                          ("backward_ms", "再計算・逆伝播", GREEN),
                          ("adam_ms", "Adam", ORANGE)]
            divisor = 1 if scope == "coherent" else 1000
        bottom = np.zeros(3)
        for field, component_label, color in components:
            values = np.array([r[field] for r in rows])/divisor
            ax.bar(positions, values, width=width, bottom=bottom, color=color,
                   edgecolor="black", linewidth=.6,
                   label=component_label if index==0 else None)
            bottom += values
        if kind == "time":
            ranges = np.array([[r["total_ms"]-r["min_ms"] for r in rows],
                               [r["max_ms"]-r["total_ms"] for r in rows]])/divisor
            ax.errorbar(positions, bottom, yerr=ranges, fmt="none", color="black",
                        capsize=4, linewidth=1, zorder=5)
            maximum = max(maximum, max(r["max_ms"] for r in rows)/divisor)
        maximum = max(maximum, max(bottom))
        for px, total, row in zip(positions, bottom, rows):
            label_y=row["max_ms"]/divisor if kind=="time" else total
            ax.annotate(f"{total:.1f}" if kind=="memory" or scope=="coherent" else f"{total:.2f}",
                        (px,label_y), textcoords="offset points", xytext=(0,9),
                        ha="center", va="bottom", fontsize=12, color="black")
        for px in positions:
            ax.text(px, -.05, label, ha="center", va="top", fontsize=11,
                    transform=ax.get_xaxis_transform(), color="black")
    ax.set_ylim(0, maximum*1.25)
    ax.set_xticks(x, [f"N = {n}" for n in NS])
    ax.tick_params(axis="x", length=0, pad=34, labelsize=12, colors="black")
    ax.tick_params(axis="y", labelsize=11, colors="black")
    ax.set_ylabel("ピークGPUメモリ (MiB)" if kind=="memory" else
                  ("1更新の実時間 (ms)" if scope=="coherent" else "1更新の実時間 (s)"), fontsize=13)
    ax.spines[["top", "right"]].set_visible(False)
    ax.yaxis.grid(True, color="#DDDDDD", linewidth=.6)
    ax.set_axisbelow(True)
    ax.legend(loc="lower left", bbox_to_anchor=(-.01,1.01), frameon=False,
              ncol=2 if kind=="memory" else 3, fontsize=12)
    light = "コヒーレント：伝播距離30 mm、Adam lr=0.02" if scope=="coherent" else \
            "インコヒーレント：30波面/更新、Zh=30 mm、Z1=50 mm、Adam lr=0.05"
    if kind == "memory":
        foot = "総ピーク：3更新のmax_memory_allocatedの最大。赤は共通状態、緑はH/H0・FFT・波面等。"
        note = ("SSD保持の共通状態はSSD上にあり、GPUの赤い部分は0。" if "shifted_ssd" in methods else
                ("共通状態：位相・目標・位相勾配・Adam 2枚＋振幅の4スカラー。" if scope=="coherent" else
                 "共通状態：振幅・位相・目標・両勾配・Adam 4枚の計9枚。"))
    else:
        foot = "ウォームアップ1更新後、3更新の総時間の中央値。同じ反復の内訳を積み上げ。誤差線は最小–最大。"
        note = ("SSD保持は転送・書き戻し・flushを含む。範囲にはパッチ位置による仕事量の差も含む。"
                if "shifted_ssd" in methods else
                "各更新で共通パッチを選び直すため、範囲にはパッチ位置による仕事量の差も含む。")
    fig.text(.10,.115,light,fontsize=11,color="black")
    fig.text(.10,.070,foot,fontsize=10.5,color="black")
    fig.text(.10,.030,note,fontsize=10.5,color="black")
    # Titles, tick labels, legend text and annotations must all stay pure black.
    for text in fig.findobj(matplotlib.text.Text):
        text.set_color("#000000")
    return fig


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input",type=Path)
    parser.add_argument("--scope", choices=("both", "coherent", "incoherent"), default="both",
                        help="Read only the selected illumination's comparison.json")
    args=parser.parse_args()
    family="Noto Sans CJK JP"
    try:
        font_manager.findfont(family,fallback_to_default=False)
    except ValueError:
        for path in (Path("/mnt/c/Windows/Fonts/YuGothR.ttc"),Path("/mnt/c/Windows/Fonts/meiryo.ttc")):
            if path.is_file():
                font_manager.fontManager.addfont(str(path))
                family=font_manager.FontProperties(fname=str(path)).get_name()
                break
        else:
            family="Hiragino Sans"
            try:
                font_manager.findfont(family,fallback_to_default=False)
            except ValueError as error:
                raise RuntimeError("Install a Japanese font or expose the Windows Yu Gothic font") from error
    plt.rcParams.update({"font.family":family,"text.color":"black",
                         "axes.labelcolor":"black","axes.titlecolor":"black",
                         "xtick.color":"black","ytick.color":"black","pdf.fonttype":42})
    scopes=("coherent","incoherent") if args.scope=="both" else (args.scope,)
    cases={scope:json.loads((args.input/scope/"comparison.json").read_text()) for scope in scopes}
    data={scope:summarize(values,scope) for scope,values in cases.items()}
    output=args.input/"graphs"
    output.mkdir(exist_ok=False)
    settings=[
        ("01_coherent_gpu_memory","coherent",("asm_gpu","shifted_gpu"),("通常ASM","C方式"),"memory","コヒーレント｜GPU保持：通常ASMとC方式"),
        ("02_coherent_gpu_time","coherent",("asm_gpu","shifted_gpu"),("通常ASM","C方式"),"time","コヒーレント｜GPU保持：1更新の計算時間"),
        ("03_incoherent_gpu_memory","incoherent",("asm_gpu","shifted_gpu"),("ASM→ASM","全面タイル→A"),"memory","インコヒーレント｜GPU保持：メモリ比較"),
        ("04_incoherent_gpu_time","incoherent",("asm_gpu","shifted_gpu"),("ASM→ASM","全面タイル→A"),"time","インコヒーレント｜GPU保持：1更新の計算時間"),
        ("05_coherent_storage_memory","coherent",("shifted_gpu","shifted_ssd"),("GPU保持","SSD保持"),"memory","コヒーレント｜C方式：GPU保持とSSD保持"),
        ("06_coherent_storage_time","coherent",("shifted_gpu","shifted_ssd"),("GPU保持","SSD保持"),"time","コヒーレント｜C方式：保持先による計算時間"),
        ("07_incoherent_storage_memory","incoherent",("shifted_gpu","shifted_ssd"),("GPU保持","SSD保持"),"memory","インコヒーレント｜全面タイル→A：保持先とメモリ"),
        ("08_incoherent_storage_time","incoherent",("shifted_gpu","shifted_ssd"),("GPU保持","SSD保持"),"time","インコヒーレント｜全面タイル→A：保持先と計算時間"),
    ]
    settings=[setting for setting in settings if setting[1] in data]
    with PdfPages(output/"memory_time_comparisons.pdf") as pdf:
        for name,scope,methods,labels,kind,title in settings:
            fig=draw(data[scope],scope,methods,labels,kind,title)
            fig.canvas.draw()
            bounds=fig.bbox
            for text in fig.findobj(matplotlib.text.Text):
                if not text.get_visible() or not text.get_text():
                    continue
                box=text.get_window_extent(fig.canvas.get_renderer())
                if box.x0 < -2 or box.y0 < -2 or box.x1 > bounds.width+2 or box.y1 > bounds.height+2:
                    raise ValueError(f"Text falls outside figure: {name}: {text.get_text()}")
            fig.savefig(output/(name+".png"),dpi=220,facecolor="white")
            fig.savefig(output/(name+".svg"),facecolor="white")
            pdf.savefig(fig,facecolor="white")
            plt.close(fig)
    rows=[row for scope in data.values() for row in scope.values()]
    with (output/"summary.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    (output/"results.json").write_text(json.dumps(cases,indent=2)+"\n")
    (output/"plot_settings.json").write_text(json.dumps(dict(memory_colors=dict(common=RED,other=GREEN),
        time_colors=dict(forward=BLUE,backward=GREEN,adam=ORANGE),text_color="#000000",
        timing="median total iteration with matching stage components; whiskers=min/max",
        coherent_common="5*N*N*4 + 4 scalar float32 values; SSD GPU common=0",
        incoherent_common="9*N*N*4; SSD GPU common=0",
        plot_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),indent=2)+"\n")
    print(f"Saved {len(settings)} PNGs, SVGs and PDF pages: {output}")


if __name__=="__main__":
    main()
