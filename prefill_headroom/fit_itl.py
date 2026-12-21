"""Fit ITL(L, B, p) to itl_points.csv and derive the prefill headroom per shape.

ITL(L, B, 0) = a0 + aB*B + aL*L                         (pure decode)
ITL(L, B, p) = ITL(L, B, 0) + o(p; B, c),   p >= 1       (mixed step)
o(p; B, c)   = f0 + fB*B + fB16*relu(B-16)               (switching to a mixed step)
             + g*p + sum_k hp_k*relu(p-k)                 (prefill tokens)
             + sum_k hn_k*(relu(B+p-k) - relu(B-k))       (GEMM knees in step tokens B+p)
             + c*(q1*min(p,128) + q2*p)                   (long decode rows on the mixed path)
with c = L/B the per-request decode context in units of 100K tokens.
All terms are linear in the parameters: one weighted least squares, weights 1/ITL.

Prefill headroom of a shape: p* = argmin_p o(p)/p (decode stall per prompt token,
C/p * o(p) for a prompt of C tokens); headroom = p* / ITL(L, B, p*) in tokens/s.
"""

import argparse
import collections
import csv
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Knots in prefill tokens p (per-sequence prefill kernels) and in total step
# tokens n = B + p (the GEMMs see every row of the step).
P_KNOTS = [16, 64]
N_KNOTS = [128, 192, 256, 512, 768]
NAMES = (
    ["a0", "aB", "aL_per_100K"]
    + ["f0", "fB", "fB16", "g"]
    + [f"hp{k}" for k in P_KNOTS]
    + [f"hn{k}" for k in N_KNOTS]
    + ["q1", "q2"]
)
TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]
SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]


def features(L, B, p):
    L, B, p = np.broadcast_arrays(*(np.asarray(x, float) for x in (L, B, p)))
    mixed = (p > 0).astype(float)
    c = L / B / 1e5
    cols = [
        np.ones_like(L),
        B,
        L / 1e5,
        mixed,
        mixed * B,
        mixed * np.maximum(B - 16, 0),
        p,
    ]
    cols += [np.maximum(p - k, 0) for k in P_KNOTS]
    cols += [
        mixed * (np.maximum(B + p - k, 0) - np.maximum(B - k, 0)) for k in N_KNOTS
    ]
    cols += [c * np.minimum(p, 128), c * p]
    return np.stack(cols, axis=-1)


def predict(theta, L, B, p):
    return features(L, B, p) @ theta


def overhead(theta, L, B, p):
    return predict(theta, L, B, p) - predict(theta, L, B, 0)


def style(ax, title=None):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(TEXT2)
    ax.tick_params(colors=TEXT2, labelsize=8)
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    if title:
        ax.set_title(title, color=TEXT, fontsize=10, loc="left")


def ctx_label(c):
    return f"{c // 1024}K"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--points", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--near",
        type=float,
        default=0.10,
        help="near-optimal band: cost within this fraction of the minimum",
    )
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    rows = [
        dict(
            ctx=int(r["ctx"]),
            B=int(r["B"]),
            p=int(r["p"]),
            L=int(r["L"]),
            itl=float(r["itl_ms"]),
        )
        for r in csv.DictReader(open(args.points))
    ]
    fit_rows = [r for r in rows if r["p"] >= 0]
    L = np.array([r["L"] for r in fit_rows])
    B = np.array([r["B"] for r in fit_rows])
    P = np.array([r["p"] for r in fit_rows])
    Y = np.array([r["itl"] for r in fit_rows])
    X = features(L, B, P)
    w = 1.0 / Y
    theta, *_ = np.linalg.lstsq(X * w[:, None], Y * w, rcond=None)
    pred = X @ theta
    rel = np.abs(pred - Y) / Y

    shapes = collections.defaultdict(dict)
    for r in rows:
        shapes[(r["ctx"], r["B"])][r["p"]] = r

    table = []
    for (ctx, b), d in sorted(shapes.items()):
        itl0, Ls = d[0]["itl"], d[0]["L"]
        ps = sorted(p for p in d if p > 0)
        cost = {p: (d[p]["itl"] - itl0) / p for p in ps}
        p_meas = min(cost, key=cost.get)
        band = [p for p in ps if cost[p] <= (1 + args.near) * cost[p_meas]]
        grid = np.arange(1, 2049 - b)
        o_fit = overhead(theta, Ls, b, grid)
        p_fit = int(grid[np.argmin(o_fit / grid)])
        itl_fit_star = float(predict(theta, Ls, b, p_fit))
        nm = {-p: d[p]["itl"] for p in d if p < 0}
        table.append(
            dict(
                ctx=ctx,
                B=b,
                L=Ls,
                itl0_ms=itl0,
                p_star=p_meas,
                band_lo=min(band),
                band_hi=max(band),
                itl_at_p_star_ms=d[p_meas]["itl"],
                cost_ms_per_tok=round(cost[p_meas], 4),
                headroom_tok_s=round(1000 * p_meas / d[p_meas]["itl"]),
                slowdown=round(d[p_meas]["itl"] / itl0, 3),
                p_star_fit=p_fit,
                headroom_fit_tok_s=round(1000 * p_fit / itl_fit_star),
                nonmixed_cost_ms_per_tok=(
                    round(min(t / c for c, t in nm.items()), 4) if nm else None
                ),
            )
        )
    with open(os.path.join(args.out, "headroom.csv"), "w") as f:
        wr = csv.DictWriter(f, fieldnames=list(table[0]))
        wr.writeheader()
        wr.writerows(table)

    mixed = P > 0
    o_meas, o_pred = [], []
    for r, yp in zip(fit_rows, pred):
        if r["p"] > 0:
            base = shapes[(r["ctx"], r["B"])][0]["itl"]
            o_meas.append(r["itl"] - base)
            o_pred.append(float(overhead(theta, r["L"], r["B"], r["p"])))
    o_err = np.abs(np.array(o_pred) - np.array(o_meas))
    summary = dict(
        params=dict(zip(NAMES, map(float, theta))),
        p_knots=P_KNOTS,
        n_knots=N_KNOTS,
        units="ms; L in tokens",
        n_points=int(len(Y)),
        itl_rel_err=dict(
            median=float(np.median(rel)),
            p95=float(np.quantile(rel, 0.95)),
            max=float(rel.max()),
        ),
        itl0_rel_err_max=float(rel[~mixed].max()),
        overhead_abs_err_ms=dict(
            median=float(np.median(o_err)),
            p95=float(np.quantile(o_err, 0.95)),
            max=float(o_err.max()),
        ),
    )
    json.dump(summary, open(os.path.join(args.out, "itl_fit.json"), "w"), indent=2)
    print(json.dumps({k: v for k, v in summary.items() if k != "params"}, indent=1))

    plot_headroom(table, pure_prefill(rows), args.out)
    plot_headroom_vs_L(table, args.out)
    plot_cost_curves(shapes, theta, args.out)
    plot_parity(Y, pred, P, args.out)
    plot_decode(shapes, theta, args.out)


def heat(ax, table, key, fmt, title, cbar_label):
    ctxs = sorted({r["ctx"] for r in table})
    bs = sorted({r["B"] for r in table})
    M = np.full((len(ctxs), len(bs)), np.nan)
    by_cell = {}
    for r in table:
        M[ctxs.index(r["ctx"]), bs.index(r["B"])] = r[key]
        by_cell[(ctxs.index(r["ctx"]), bs.index(r["B"]))] = r
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("seq", SEQ)
    cmap.set_bad("#f5f5f5")
    im = ax.imshow(M, cmap=cmap, aspect="auto", origin="lower")
    lo, hi = np.nanmin(M), np.nanmax(M)
    for i in range(len(ctxs)):
        for j in range(len(bs)):
            if np.isnan(M[i, j]):
                ax.text(
                    j,
                    i,
                    "over KV\nbudget",
                    ha="center",
                    va="center",
                    fontsize=6.5,
                    color=TEXT2,
                )
                continue
            dark = (M[i, j] - lo) / max(hi - lo, 1e-9) > 0.55
            ax.text(
                j,
                i,
                fmt(by_cell[(i, j)]),
                ha="center",
                va="center",
                fontsize=8,
                color="white" if dark else TEXT,
            )
    ax.set_xticks(range(len(bs)), bs)
    ax.set_yticks(range(len(ctxs)), map(ctx_label, ctxs))
    ax.set_xlabel("decode batch size B", color=TEXT2, fontsize=9)
    ax.set_ylabel("context per decode request", color=TEXT2, fontsize=9)
    ax.tick_params(colors=TEXT2, labelsize=8)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title, color=TEXT, fontsize=10, loc="left")
    cb = plt.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label(cbar_label, color=TEXT2, fontsize=8)
    cb.ax.tick_params(labelsize=7, colors=TEXT2)
    cb.outline.set_visible(False)


def pure_prefill(rows):
    """(chunk, tokens/s) of the fastest non-mixed chunk: prefill steps with
    every decode row paused, median over shapes."""
    steps = collections.defaultdict(list)
    for r in rows:
        if r["p"] < 0:
            steps[-r["p"]].append(r["itl"])
    rates = {c: 1000 * c / float(np.median(t)) for c, t in steps.items()}
    best = max(rates, key=rates.get)
    return best, rates[best]


def plot_headroom(table, pure, out):
    chunk, pure_tok_s = pure
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.0))
    heat(
        axes[0],
        table,
        "headroom_tok_s",
        lambda r: f"{r['headroom_tok_s']/1000:.1f}k\n{100 * r['headroom_tok_s'] / pure_tok_s:.0f}%",
        "Prefill headroom  p*/ITL(L,B,p*)\n"
        f"% of pure prefill without decode: {pure_tok_s/1000:.1f}k tok/s "
        f"(non-mixed, chunk {chunk})",
        "prefill tokens/s while decoding",
    )
    heat(
        axes[1],
        table,
        "p_star",
        lambda r: f"{r['p_star']}\n({r['band_lo']}-{r['band_hi']})",
        "Optimal prefill tokens per step p*",
        "p* (tokens); in brackets: within 10% of min cost",
    )
    heat(
        axes[2],
        table,
        "slowdown",
        lambda r: f"{r['slowdown']:.2f}x",
        "Decode ITL at p*, relative to pure decode",
        "ITL(p*) / ITL(0)",
    )
    fig.suptitle(
        "Qwen3.8-27B on 1x H200, mixed chunked prefill (measured p grid)",
        color=TEXT,
        fontsize=11,
        x=0.01,
        ha="left",
    )
    fig.tight_layout()
    fig.savefig(os.path.join(out, "headroom_heatmap.png"), dpi=150)
    plt.close(fig)


def plot_headroom_vs_L(table, out):
    fig, ax = plt.subplots(figsize=(9, 5.2))
    for i, b in enumerate(sorted({r["B"] for r in table})):
        rs = sorted((r for r in table if r["B"] == b), key=lambda r: r["L"])
        x = [r["L"] for r in rs]
        y = [r["headroom_tok_s"] / 1000 for r in rs]
        ax.plot(x, y, "-o", color=SERIES[i], lw=2, ms=6, mec="white", mew=1.2,
                label=f"B={b}")
    ax.set_xscale("log", base=2)
    ticks = [2**k for k in range(10, 21, 2)]
    ax.set_xticks(ticks, [f"{t // 1024}K" if t < 2**20 else f"{t // 2**20}M" for t in ticks])
    ax.set_ylim(0, None)
    ax.set_xlabel("total decode context L (sum over the batch, tokens)", color=TEXT2)
    ax.set_ylabel("prefill headroom p*/ITL(L,B,p*)  (k tokens/s)", color=TEXT2)
    style(ax, "Prefill headroom vs total decode context, one line per batch size")
    ax.legend(frameon=False, fontsize=8, labelcolor=TEXT, ncol=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "headroom_vs_L.png"), dpi=150)
    plt.close(fig)


def plot_cost_curves(shapes, theta, out):
    pick = [(1024, 1), (16384, 64), (65536, 16), (131072, 1)]
    pick = [k for k in pick if k in shapes]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    for i, key in enumerate(pick):
        d = shapes[key]
        itl0 = d[0]["itl"]
        ps = np.array(sorted(p for p in d if p > 0))
        cost = np.array([(d[p]["itl"] - itl0) / p for p in ps])
        grid = np.unique(np.round(np.geomspace(1, 2048 - key[1], 300)).astype(int))
        fit = overhead(theta, d[0]["L"], key[1], grid) / grid
        col = SERIES[i]
        ax.plot(grid, fit, color=col, lw=1.5)
        ax.plot(
            ps,
            cost,
            "o",
            color=col,
            ms=4.5,
            mec="white",
            mew=1,
            label=f"B={key[1]}, {ctx_label(key[0])} ctx",
        )
    nm = [shapes[k][-1024]["itl"] / 1024 for k in shapes if -1024 in shapes[k]]
    ax.axhline(np.median(nm), color=TEXT2, lw=1, ls="--")
    ax.text(
        1.1,
        np.median(nm) * 1.06,
        "non-mixed (prefill pauses decode), chunk 1024",
        color=TEXT2,
        fontsize=8,
    )
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("prefill tokens per step p", color=TEXT2)
    ax.set_ylabel("decode stall per prompt token  o(p)/p  (ms)", color=TEXT2)
    style(
        ax,
        "Cost of prefilling one prompt token, by step size (dots measured, lines fit)",
    )
    ax.legend(frameon=False, fontsize=8, labelcolor=TEXT)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "cost_per_token.png"), dpi=150)
    plt.close(fig)


def plot_parity(Y, pred, P, out):
    fig, ax = plt.subplots(figsize=(5.2, 5))
    ax.plot(
        Y[P > 0],
        pred[P > 0],
        "o",
        color=SERIES[1],
        ms=4,
        mec="white",
        mew=0.8,
        label="mixed (p>=1)",
    )
    ax.plot(
        Y[P == 0],
        pred[P == 0],
        "o",
        color=SERIES[0],
        ms=5,
        mec="white",
        mew=0.8,
        label="pure decode (p=0)",
    )
    lim = [10, Y.max() * 1.1]
    ax.plot(lim, lim, color=TEXT2, lw=0.8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("measured ITL (ms)", color=TEXT2)
    ax.set_ylabel("fitted ITL (ms)", color=TEXT2)
    style(ax, "Fit vs measurement")
    ax.legend(frameon=False, fontsize=8, labelcolor=TEXT)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fit_parity.png"), dpi=150)
    plt.close(fig)


def plot_decode(shapes, theta, out):
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ctxs = sorted({k[0] for k in shapes})
    for i, c in enumerate(ctxs):
        ks = sorted(k for k in shapes if k[0] == c)
        b = np.array([k[1] for k in ks])
        y = np.array([shapes[k][0]["itl"] for k in ks])
        Ls = np.array([shapes[k][0]["L"] for k in ks])
        ax.plot(b, predict(theta, Ls, b, np.zeros_like(b)), color=SERIES[i], lw=1.5)
        ax.plot(
            b,
            y,
            "o",
            color=SERIES[i],
            ms=5,
            mec="white",
            mew=1,
            label=f"{ctx_label(c)} ctx",
        )
    ax.set_xscale("log", base=2)
    ax.set_xlabel("decode batch size B", color=TEXT2)
    ax.set_ylabel("ITL(L,B,0) (ms)", color=TEXT2)
    style(ax, "Pure decode ITL (dots measured, lines fit)")
    ax.legend(frameon=False, fontsize=8, labelcolor=TEXT)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "decode_itl.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
