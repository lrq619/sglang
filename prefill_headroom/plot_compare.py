"""Compare mixed-step delay across GDN prefill configurations (L=4096).

Left: delay at p=1 against decode batch B. Right: delay against prefill
tokens per step p, at B=32. One line per configuration.
Run: uv run --with matplotlib python prefill_headroom/plot_compare.py --out ... NAME=RUN_DIR ...
"""

import argparse
import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SLOTS = [
    "#257de0",
    "#f47230",
    "#00b894",
]  # first three categorical slots, validated all-pairs
STYLES = ["-", "--", ":"]  # secondary encoding: orange and aqua are below 3:1 on white


def load(run_dir):
    with open(f"{run_dir}/overhead.csv") as f:
        return [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def line(ax, xs, ys, i, label):
    ax.plot(
        xs,
        ys,
        STYLES[i],
        color=SLOTS[i],
        lw=2,
        marker="o",
        ms=6,
        mec="white",
        mew=1.5,
        label=label,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--B", type=int, default=32)
    ap.add_argument("runs", nargs="+", help="NAME=RUN_DIR")
    args = ap.parse_args()
    runs = [(r.split("=", 1)[0], load(r.split("=", 1)[1])) for r in args.runs]
    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 5.4), dpi=150)
    for i, (name, rows) in enumerate(runs):
        pts = sorted(
            (r["B"], r["gpu_over_ms"]) for r in rows if r["L"] == 4096 and r["p"] == 1
        )
        line(a, *zip(*pts), i, name)
        pts = sorted(
            (r["p"], r["gpu_over_ms"])
            for r in rows
            if r["L"] == 4096 and r["B"] == args.B
        )
        line(b, *zip(*pts), i, name)
    a.set_xticks([1, 4, 16, 32, 64])
    a.set_xlabel("decode batch size B", color=INK, fontsize=10)
    a.set_ylabel("delay added to every decode request (ms)", color=INK, fontsize=10)
    a.set_title("Adding 1 prefill token, L=4k", color=INK, fontsize=11, loc="left")
    b.set_xscale("log", base=2)
    ps = [1, 8, 32, 128, 256, 512, 1024, 2048]
    b.set_xticks(ps)
    b.set_xticklabels([str(p) for p in ps])
    b.set_xlabel("prefill tokens per step p (log)", color=INK, fontsize=10)
    b.set_ylabel("delay added to every decode request (ms)", color=INK, fontsize=10)
    b.set_title(
        f"Adding p prefill tokens, B={args.B}, L=4k", color=INK, fontsize=11, loc="left"
    )
    for ax in (a, b):
        style(ax)
        ax.set_ylim(bottom=0)
        ax.legend(frameon=False, fontsize=9, labelcolor=INK, loc="upper left")
    fig.text(
        0.01,
        0.005,
        "Qwen3.8-27B TP1 H100 NVL, mixed chunk 2048, breakable prefill graph. "
        "GPU time from ForwardPassMetrics, median of 6 probes.",
        fontsize=8,
        color=INK2,
    )
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(args.out, facecolor="white")
    print(args.out)


if __name__ == "__main__":
    main()
