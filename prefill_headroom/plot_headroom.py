"""Figures for the fine p sweep: overhead(p) with the ITL budget, and headroom.

usage: plot_headroom.py --run-dir <r7 run dir>
"""

import argparse
import collections
import csv
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

L_COLORS = {1024: "#84b9f3", 4096: "#2370cd", 8192: "#1757ac", 16384: "#0e3d7e"}
INK, MUTED, GRID = "#1f2328", "#59636e", "#d8dee4"


def load(run_dir):
    curves = collections.defaultdict(dict)
    for r in csv.DictReader(open(f"{run_dir}/overhead.csv")):
        p = int(r["p"])
        if p <= 128:
            curves[(int(r["B"]), int(r["L"]))][p] = float(r["gpu_over_ms"])
    head = {(h["B"], h["L"]): h for h in json.load(open(f"{run_dir}/headroom.json"))}
    return curves, head


def style(ax):
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)


def fig_curves(curves, head, out):
    Bs = sorted({b for b, _ in curves})
    fig, axes = plt.subplots(1, len(Bs), figsize=(3.1 * len(Bs), 3.4), sharey=True)
    for ax, B in zip(axes, Bs):
        style(ax)
        for (b, L), c in sorted(curves.items()):
            if b != B:
                continue
            ps = sorted(c)
            ax.plot(
                ps,
                [c[p] for p in ps],
                color=L_COLORS[L],
                lw=2,
                marker="o",
                ms=3.5,
                label=f"L={L // 1024}k",
            )
            h = head[(b, L)]
            ax.axhline(h["budget_ms"], color=L_COLORS[L], lw=1, ls="--", alpha=0.8)
            if h["p_star"] > 0:
                ax.plot(
                    [h["p_star"]],
                    [h["budget_ms"]],
                    marker="D",
                    ms=6,
                    color=L_COLORS[L],
                    mec="white",
                    mew=1.5,
                    zorder=5,
                )
        ax.set_title(f"B={B}", fontsize=10, color=INK)
        ax.set_xlabel("prefill tokens per mixed step (p)", fontsize=8, color=MUTED)
        ax.set_xlim(0, 132)
        ax.set_ylim(0, 20)
    axes[0].set_ylabel(
        "extra time of the mixed step vs decode (ms)", fontsize=8, color=MUTED
    )
    axes[0].legend(fontsize=7, frameon=False, loc="upper left")
    fig.suptitle(
        "Overhead of one mixed step vs p.  Dashed: budget 3 ms + 10% x ITL;"
        "  diamond: p* where the curve crosses it",
        fontsize=10,
        color=INK,
        x=0.01,
        ha="left",
    )
    fig.tight_layout()
    fig.savefig(out, dpi=150)


def fig_headroom(head, out):
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    style(ax)
    by_L = collections.defaultdict(list)
    for (B, L), h in sorted(head.items()):
        by_L[L].append((B, h["headroom_tok_s"], h["p_star"]))
    for L, pts in sorted(by_L.items()):
        xs = [b for b, _, _ in pts]
        ys = [y for _, y, _ in pts]
        ax.plot(xs, ys, color=L_COLORS[L], lw=2, marker="o", ms=5)
        ax.annotate(
            f"L={L // 1024}k",
            (xs[-1], ys[-1]),
            xytext=(6, 0),
            textcoords="offset points",
            fontsize=8,
            color=INK,
            va="center",
        )
        for b, y, p in pts:
            ax.annotate(
                f"p*={p:.0f}",
                (b, y),
                xytext=(0, 7),
                textcoords="offset points",
                fontsize=6.5,
                color=MUTED,
                ha="center",
            )
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 4, 16, 32, 64])
    ax.set_xticklabels(["1", "4", "16", "32", "64"])
    ax.set_xlabel("decode batch size B", fontsize=9, color=MUTED)
    ax.set_ylabel("prefill headroom (tok/s)", fontsize=9, color=MUTED)
    ax.set_ylim(0, None)
    ax.set_title(
        "Single-probe model: p* tokens in EVERY step, ITL' - 3 ms <= 1.1 ITL",
        fontsize=10,
        color=INK,
        loc="left",
    )
    fig.tight_layout()
    fig.savefig(out, dpi=150)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    args = ap.parse_args()
    curves, head = load(args.run_dir)
    fig_curves(curves, head, os.path.join(args.run_dir, "overhead_vs_p.png"))
    fig_headroom(head, os.path.join(args.run_dir, "headroom_model.png"))
