"""Steady-state validation figure: every-step mixing vs paced (duty-cycle) mixing.

usage: plot_steady.py --run-dir <r7 run dir>
"""

import argparse
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

B_COLORS = {1: "#84b9f3", 4: "#519ced", 16: "#2370cd", 32: "#1757ac", 64: "#0e3d7e"}
INK, MUTED, GRID, TARGET = "#1f2328", "#59636e", "#d8dee4", "#f47230"


def load(run_dir):
    rows = []
    for path in glob.glob(f"{run_dir}/steady/*/steady.json") + glob.glob(
        f"{run_dir}/duty*/B*/steady.json"
    ):
        j = json.load(open(path))
        b, m = j["baseline"], j["mixed"]
        if "itl_mean_ms" not in m:
            continue
        mode = "every" if "/steady/" in path else "paced"
        if mode == "paced" and m["mixed_frac"] > 0.9:
            mode = "every"  # pacing faster than the mixed step: every step mixed
        rows.append(
            dict(
                B=j["B"],
                p=j["p"],
                mode=mode,
                itl_up=100 * (m["itl_mean_ms"] / b["itl_mean_ms"] - 1),
                tok_s=m["prefill_tok_s"],
                p99=m["itl_p99_ms"],
                base=b["itl_mean_ms"],
            )
        )
    return rows


def style(ax):
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)


def main(run_dir):
    rows = load(run_dir)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.5, 4.2))
    style(a1)
    style(a2)
    for r in rows:
        mk = "X" if r["mode"] == "every" else "o"
        a1.scatter(
            r["tok_s"],
            r["itl_up"],
            s=48,
            marker=mk,
            color=B_COLORS[r["B"]],
            edgecolor="white",
            linewidth=1.5,
            zorder=3,
        )
        if r["mode"] == "paced":
            a2.scatter(
                r["p"],
                r["p99"] / r["base"],
                s=48,
                color=B_COLORS[r["B"]],
                edgecolor="white",
                linewidth=1.5,
                zorder=3,
            )
    a1.axhline(10, color=TARGET, lw=1.5, ls="--")
    a1.text(30, 13, "+10% average ITL", color=INK, fontsize=8)
    a1.text(
        700,
        95,
        "every step mixed (X):\nmixed-step host floor ~35-45 ms",
        fontsize=8,
        color=INK,
    )
    a1.text(
        1100,
        20,
        "paced mixing (o):\none p-token chunk every k steps",
        fontsize=8,
        color=INK,
    )
    a1.set_xlabel("prefill throughput absorbed (tok/s)", fontsize=9, color=MUTED)
    a1.set_ylabel("average decode ITL increase (%)", fontsize=9, color=MUTED)
    a1.set_xlim(0, 1450)
    a1.set_ylim(0, 115)
    a1.set_title(
        "Steady state: what a 10% average-ITL budget buys",
        fontsize=10,
        color=INK,
        loc="left",
    )
    a2.set_xscale("log", base=2)
    a2.set_xticks([24, 32, 64, 128, 512])
    a2.set_xticklabels(["24", "32", "64", "128", "512"])
    a2.axhline(1.1, color=TARGET, lw=1.5, ls="--")
    a2.set_xlabel("tokens per mixed step (p), paced runs", fontsize=9, color=MUTED)
    a2.set_ylabel("p99 token gap / baseline ITL", fontsize=9, color=MUTED)
    a2.set_ylim(0, 3.2)
    a2.set_title(
        "...but every mixed step is one long token gap",
        fontsize=10,
        color=INK,
        loc="left",
    )
    handles = [
        plt.Line2D(
            [], [], marker="o", ls="", color=c, mec="white", ms=8, label=f"B={b}"
        )
        for b, c in B_COLORS.items()
        if any(r["B"] == b for r in rows)
    ]
    a2.legend(handles=handles, fontsize=8, frameon=False, loc="lower right")
    fig.tight_layout()
    out = os.path.join(run_dir, "steady_validation.png")
    fig.savefig(out, dpi=150)
    json.dump(rows, open(os.path.join(run_dir, "steady_summary.json"), "w"), indent=1)
    print(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    main(ap.parse_args().run_dir)
