"""Reduce profile_itl.py output to per-(ctx, B, p) points: itl_points.csv.

Steps are classified by content: decode-only -> p=0; mixed -> p=prefill tokens;
prefill-only -> p=-c (non-mixed chunk c, decode rows paused). Steps whose decode
row count differs from the shape's B are transitions and dropped.

Pure-decode ITL drifts by 1-2 ms between passes at the same L, as much as o(p)
at small p, so every mixed step is compared with the decode-only steps around
its own p block (local baseline), and overheads are pooled across passes:
itl_ms(p) = itl_ms(0) + median(step - local baseline).
"""

import argparse
import bisect
import collections
import csv
import json
import os
import statistics

ap = argparse.ArgumentParser()
ap.add_argument("--runs", nargs="+", required=True, help="dirs with fpm.jsonl")
ap.add_argument("--out", required=True)
ap.add_argument("--skip", type=int, default=2, help="warmup steps per mixed p")
ap.add_argument("--window-s", type=float, default=3.0, help="local baseline window")
ap.add_argument("--min-baseline", type=int, default=4)
args = ap.parse_args()


def load(path):
    shapes = collections.defaultdict(
        lambda: dict(
            dec=[],
            mixed=collections.defaultdict(list),
            nm=collections.defaultdict(list),
        )
    )
    for line in open(path):
        r = json.loads(line)
        if r["gpu_s"] <= 0 or r.get("B", -1) < 0:
            continue
        s = shapes[(r["ctx"], r["B"])]
        p = r["prefill_tokens"]
        if r["n_decode"] == 0 and p > 0:
            if r["phase"].startswith("nonmixed"):
                s["nm"][p].append(r)
        elif r["n_decode"] != r["B"]:
            continue
        elif p == 0:
            s["dec"].append(r)
        elif r["phase"] == f"mixed{p}":
            s["mixed"][p].append(r)
    return shapes


dec = collections.defaultdict(list)  # (ctx,B) -> decode-only steps
over = collections.defaultdict(list)  # (ctx,B,p) -> (overhead_ms, L, prefix)
nonmixed = collections.defaultdict(list)  # (ctx,B,c) -> prefill-only steps
for d in args.runs:
    for key, s in load(os.path.join(d, "fpm.jsonl")).items():
        D = sorted(s["dec"], key=lambda r: r["t_recv"])
        dt = [r["t_recv"] for r in D]
        dec[key] += D
        for p, rs in s["mixed"].items():
            rs = rs[args.skip :]
            if len(rs) < 3:
                continue
            lo = bisect.bisect_left(dt, rs[0]["t_recv"] - args.window_s)
            hi = bisect.bisect_right(dt, rs[-1]["t_recv"] + args.window_s)
            base = D[lo:hi] if hi - lo >= args.min_baseline else D
            b = statistics.median(r["gpu_s"] for r in base) * 1e3
            over[key + (p,)] += [
                (r["gpu_s"] * 1e3 - b, r["decode_kv"], r["prefill_kv"]) for r in rs
            ]
        for c, rs in s["nm"].items():
            nonmixed[key + (c,)] += rs


def q(vals, f):
    v = sorted(vals)
    return round(v[min(int(f * len(v)), len(v) - 1)], 3)


rows = []
for key, D in sorted(dec.items()):
    g = [r["gpu_s"] * 1e3 for r in D]
    itl0 = statistics.median(g)
    rows.append(
        dict(
            ctx=key[0],
            B=key[1],
            p=0,
            n=len(g),
            L=int(statistics.median(r["decode_kv"] for r in D)),
            prefix=0,
            itl_ms=round(itl0, 3),
            p10=q(g, 0.1),
            p90=q(g, 0.9),
        )
    )
    for (c, b, p), o in sorted(over.items()):
        if (c, b) != key:
            continue
        ov = [x[0] for x in o]
        rows.append(
            dict(
                ctx=c,
                B=b,
                p=p,
                n=len(ov),
                L=int(statistics.median(x[1] for x in o)),
                prefix=int(statistics.median(x[2] for x in o)),
                itl_ms=round(itl0 + statistics.median(ov), 3),
                p10=round(itl0 + q(ov, 0.1), 3),
                p90=round(itl0 + q(ov, 0.9), 3),
            )
        )
    for (c, b, chunk), rs in sorted(nonmixed.items()):
        if (c, b) != key:
            continue
        t = [r["gpu_s"] * 1e3 for r in rs]
        rows.append(
            dict(
                ctx=c,
                B=b,
                p=-chunk,
                n=len(t),
                L=0,
                prefix=int(statistics.median(r["prefill_kv"] for r in rs)),
                itl_ms=round(statistics.median(t), 3),
                p10=q(t, 0.1),
                p90=q(t, 0.9),
            )
        )

os.makedirs(args.out, exist_ok=True)
with open(os.path.join(args.out, "itl_points.csv"), "w") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print(len(rows), "points")
