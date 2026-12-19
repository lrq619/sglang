"""Plot round-1 overheads: mixed step vs separate prefill step.

Left: delay a mixed step adds at p=1, against decode batch B, one line per
context length L. Right: delay added to decode requests, against prefill tokens per step p,
one line per B (L=4096), with separate prefill for comparison.
Run: uv run --with matplotlib python prefill_headroom/plot_overhead.py --run-dir ... --ctl-dir ...
"""

import argparse
import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE_ORDINAL = [
    "#84b9f3",
    "#519ced",
    "#2370cd",
    "#1757ac",
    "#0e3d7e",
]  # validated --ordinal
ORANGE = "#f47230"  # contrast WARN on white: always dashed + direct-labeled
GRAY = "#9c9c9c"

# Separate (non-mixed) prefill step time, ms. 1024/2048 measured as pure prefill
# steps in this run's FPM data; p <= 512 has no pure measurement, so it is
# estimated as the B=1 mixed step minus one decode row (0.67 ms).
PURE_PREFILL_MS = {1024: 125.6, 2048: 237.8}
DECODE_ROW_MS = 0.67


def load(path):
    with open(path) as f:
        return [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def end_label(ax, x, y, text, color, dy=0):
    ax.annotate(
        text,
        (x, y),
        xytext=(6, dy),
        textcoords="offset points",
        va="center",
        fontsize=9,
        color=INK,
    )
    ax.plot([x], [y], "o", color=color, markersize=0)


def plot_fixed(ax, rows, ctl_rows):
    Ls = sorted({r["L"] for r in rows})
    colors = dict(zip(Ls, BLUE_ORDINAL))
    for L in Ls:
        pts = sorted(
            (r["B"], r["gpu_over_ms"]) for r in rows if r["L"] == L and r["p"] == 1
        )
        xs, ys = zip(*pts)
        ax.plot(
            xs,
            ys,
            "-o",
            color=colors[L],
            lw=2,
            ms=6,
            mec="white",
            mew=1.5,
            label=f"mixed, L={int(L) // 1024}k",
        )
    ctl = sorted(
        (r["B"], r["gpu_over_ms"]) for r in ctl_rows if r["L"] == 4096 and r["p"] == 1
    )
    xs, ys = zip(*ctl)
    ax.plot(
        xs,
        ys,
        ":",
        color=GRAY,
        lw=2,
        marker="s",
        ms=6,
        mec="white",
        mew=1.5,
        label="mixed, no prefill graph, L=4k",
    )
    end_label(ax, xs[-1], ys[-1] + 3, "no prefill graph", GRAY)
    sep = (
        next(
            r["mixed_ms"]
            for r in rows
            if r["B"] == 1 and r["L"] == 4096 and r["p"] == 1
        )
        - DECODE_ROW_MS
    )
    ax.axhline(sep, color=ORANGE, lw=2, ls="--", label="separate prefill step (est.)")
    ax.annotate(
        f"separate prefill step, 1 token: ~{sep:.0f} ms (est.)",
        (1, sep),
        xytext=(0, 6),
        textcoords="offset points",
        fontsize=9,
        color=INK,
    )
    ax.annotate(
        "fit: 5.3 ms + 0.67 ms x B",
        (40, 5.3 + 0.67 * 40),
        xytext=(10, -18),
        textcoords="offset points",
        fontsize=9,
        color=INK2,
    )
    ax.set_xlabel("decode batch size B", color=INK, fontsize=10)
    ax.set_ylabel("extra GPU time vs a decode-only step (ms)", color=INK, fontsize=10)
    ax.set_title(
        "Overhead of adding 1 prefill token", color=INK, fontsize=11, loc="left"
    )
    ax.set_xticks([1, 4, 16, 32, 64])
    ax.set_ylim(0, 58)
    style(ax)
    ax.legend(
        frameon=False,
        fontsize=8.5,
        labelcolor=INK,
        loc="lower right",
        title="all L lines overlap",
        title_fontsize=8.5,
    )


def separate_ms(rows, p):
    if p in PURE_PREFILL_MS:
        return PURE_PREFILL_MS[p], True
    b1 = next(
        r["mixed_ms"] for r in rows if r["B"] == 1 and r["L"] == 4096 and r["p"] == p
    )
    return b1 - DECODE_ROW_MS, False


def plot_per_token(ax, rows):
    L = 4096
    Bs = sorted({r["B"] for r in rows if r["L"] == L})
    colors = dict(zip(Bs, BLUE_ORDINAL))
    for B in Bs:
        pts = sorted(
            (r["p"], r["gpu_over_ms"]) for r in rows if r["L"] == L and r["B"] == B
        )
        xs, ys = zip(*pts)
        ax.plot(
            xs,
            ys,
            "-o",
            color=colors[B],
            lw=2,
            ms=6,
            mec="white",
            mew=1.5,
            label=f"mixed, B={int(B)}",
        )
        if B == 1:
            continue  # B=1 and B=4 overlap; one label below covers both
        text = "B=1, 4" if B == 4 else f"B={int(B)}"
        ax.annotate(
            text,
            (xs[2], ys[2]),
            xytext=(0, -12 if B == 4 else 7),
            textcoords="offset points",
            ha="center",
            va="center",
            fontsize=9,
            color=INK,
        )
    ps = [1, 8, 32, 128, 256, 512, 1024, 2048]
    sep = [separate_ms(rows, p) for p in ps]
    ax.plot(
        ps, [ms for ms, _ in sep], "--", color=ORANGE, lw=2, label="separate prefill"
    )
    for p, (ms, measured) in zip(ps, sep):
        ax.plot(
            [p],
            [ms],
            "o",
            ms=7,
            color=ORANGE if measured else "white",
            mec=ORANGE,
            mew=1.5,
        )
    ax.text(
        0.03,
        0.97,
        "orange dashed = separate prefill step (same for every B)\nfilled = measured, hollow = estimated\nmixed: extra time vs a decode-only step",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=9,
        color=INK,
    )
    ax.set_xscale("log", base=2)
    ax.set_xticks(ps)
    ax.set_xticklabels([str(p) for p in ps])
    ax.set_xlim(0.6, 3000)
    ax.set_xlabel("prefill tokens per step p (log)", color=INK, fontsize=10)
    ax.set_ylabel("delay added to every decode request (ms)", color=INK, fontsize=10)
    ax.set_title(
        "Delay prefill causes to decode, L=4k", color=INK, fontsize=11, loc="left"
    )
    style(ax)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--ctl-dir", required=True)
    args = ap.parse_args()
    rows = load(f"{args.run_dir}/overhead.csv")
    ctl_rows = load(f"{args.ctl_dir}/overhead.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 5.6), dpi=150)
    plot_fixed(a, rows, ctl_rows)
    plot_per_token(b, rows)
    fig.text(
        0.01,
        0.005,
        "Qwen3.8-27B TP1 H100 NVL, mixed chunk 2048, breakable prefill graph. "
        "GPU time from ForwardPassMetrics, median of 6 probes.",
        fontsize=8,
        color=INK2,
    )
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    out = f"{args.run_dir}/overhead.png"
    fig.savefig(out, facecolor="white")
    print(out)


if __name__ == "__main__":
    main()
