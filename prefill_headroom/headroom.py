"""Prefill headroom per decode shape from a fine p sweep (overhead.csv).

Headroom definition (fixed cost excluded from the ITL budget):
  largest p with overhead(p) - F <= slack * ITL, then headroom = p / (ITL + overhead(p)).
overhead(p) is made monotone (running max) and interpolated linearly between
measured p, so noise cannot open a spurious gap.
"""

import argparse
import collections
import csv
import json


def load(path):
    rows = collections.defaultdict(dict)
    itl = collections.defaultdict(list)
    for r in csv.DictReader(open(path)):
        key = (int(r["B"]), int(r["L"]))
        p = int(r["p"])
        if p <= 256:
            rows[key][p] = float(r["gpu_over_ms"])
            itl[key].append(float(r["itl_ms"]))
    return rows, {k: sorted(v)[len(v) // 2] for k, v in itl.items()}


def monotone(curve):
    ps = sorted(curve)
    out, hi = [], float("-inf")
    for p in ps:
        hi = max(hi, curve[p])
        out.append((p, hi))
    return out


def solve(curve, budget):
    pts = monotone(curve)
    if pts[0][1] > budget:
        return 0.0, pts[0][1]
    for (p0, o0), (p1, o1) in zip(pts, pts[1:]):
        if o1 > budget:
            p = p0 + (p1 - p0) * (budget - o0) / (o1 - o0) if o1 > o0 else p0
            return p, budget
    return float(pts[-1][0]), pts[-1][1]  # budget not reached within sweep


def main(args):
    rows, itl = load(args.csv)
    out = []
    for key in sorted(rows):
        B, L = key
        base = itl[key]
        budget = args.fixed_ms + args.slack * base
        p, over = solve(rows[key], budget)
        out.append(
            dict(
                B=B,
                L=L,
                itl_ms=base,
                budget_ms=budget,
                p_star=p,
                itl_prime_ms=base + over,
                headroom_tok_s=1e3 * p / (base + over),
                capped=p >= max(rows[key]),
            )
        )
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    print(f"F={args.fixed_ms} ms, slack={args.slack:.0%}")
    print("  B     L    ITL  budget    p*   ITL'   headroom tok/s")
    for r in out:
        print(
            f"{r['B']:3d} {r['L']:5d} {r['itl_ms']:6.1f} {r['budget_ms']:6.1f} "
            f"{r['p_star']:5.0f} {r['itl_prime_ms']:6.1f} {r['headroom_tok_s']:8.0f}"
            + ("  (>= sweep max)" if r["capped"] else "")
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fixed-ms", type=float, default=3.0)
    ap.add_argument("--slack", type=float, default=0.10)
    main(ap.parse_args())
