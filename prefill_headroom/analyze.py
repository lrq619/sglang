"""Turn probe.py raw data into the per-shape overhead table.

GPU (FPM): overhead(p) = median over probes of [mixed-step GPU span
 - median of the decode-only steps just before it].
Wall: from FPM receive times, see step_overheads.
"""

import argparse
import glob
import json
import os
import statistics as st


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def _is_decode(r, B):
    return r["n_prefill_reqs"] == 0 and r["n_decode"] == B and r["gpu_s"] > 0


def step_overheads(fpm, B, n_local=5):
    """Map p -> per-probe dicts of GPU and wall-clock overhead (ms).

    FPM t_recv tracks token delivery to the client (~0.3 ms later), so it is
    the wall clock. Launching a mixed step blocks the CPU, which holds back
    the previous decode step's output; the wall cost is therefore taken over
    the pair (previous decode step, mixed step).
    """
    recs = sorted(fpm, key=lambda r: r["counter"])
    out = {}
    for i, r in enumerate(recs):
        if not (r["n_prefill_reqs"] == 1 and r["n_decode"] == B) or i < 3:
            continue
        if not (_is_decode(recs[i - 1], B) and _is_decode(recs[i - 2], B)):
            continue
        lo = max(1, i - 3 * n_local)
        prev = [x["gpu_s"] for x in recs[lo:i] if _is_decode(x, B)][-n_local:]
        gaps = [
            recs[j]["t_recv"] - recs[j - 1]["t_recv"]
            for j in range(lo, i - 1)
            if _is_decode(recs[j], B) and _is_decode(recs[j - 1], B)
        ][-n_local:]
        if len(prev) < 2 or len(gaps) < 2:
            continue
        itl = st.median(gaps)
        t = [recs[k]["t_recv"] for k in (i - 2, i - 1, i)]
        out.setdefault(r["prefill_tokens"], []).append(
            dict(
                mixed_ms=r["gpu_s"] * 1e3,
                decode_ms=st.median(prev) * 1e3,
                itl_ms=itl * 1e3,
                wall_pair_over_ms=(t[2] - t[0] - 2 * itl) * 1e3,
                wall_max_itl_ms=max(t[1] - t[0], t[2] - t[1]) * 1e3,
                ctx=r["decode_kv"] / B,
            )
        )
    return out


def _max_interval_near(it, t, half):
    ds = [d for end, d in it if abs(end - t) <= half]
    return max(ds) if ds else None


def client_overheads(streams, probes):
    """Map p -> client-side ITL increase (ms) per probe, and the baseline ITL.

    Per stream: the largest inter-token interval ending within one ITL of the
    probe's completion, minus the same statistic three ITLs earlier (no probe
    there, gap >= 6 steps); median over streams.
    """
    itls = []
    for s in streams:
        ts = [t for t, _ in s]
        itls.append([(ts[k], ts[k] - ts[k - 1]) for k in range(1, len(ts))])
    base = st.median([st.median([d for _, d in it]) for it in itls if it])
    out = {}
    for pr in probes:
        deltas = []
        for it in itls:
            hit = _max_interval_near(it, pr["t_done"], base)
            ctl = _max_interval_near(it, pr["t_done"] - 3 * base, base)
            if hit is not None and ctl is not None:
                deltas.append((hit - ctl) * 1e3)
        if deltas:
            out.setdefault(pr["p"], []).append(st.median(deltas))
    return out, base * 1e3


def analyze_shape(d):
    meta = json.load(open(f"{d}/meta.json"))
    B, L = meta["B"], meta["L"]
    per_p = step_overheads(load_jsonl(f"{d}/fpm.jsonl"), B)
    rows = []
    for p in sorted(per_p):
        g = per_p[p]
        med = lambda k: st.median([x[k] for x in g])
        rows.append(
            dict(
                B=B,
                L=L,
                p=p,
                n=len(g),
                ctx=med("ctx"),
                decode_ms=med("decode_ms"),
                mixed_ms=med("mixed_ms"),
                gpu_over_ms=st.median([x["mixed_ms"] - x["decode_ms"] for x in g]),
                itl_ms=med("itl_ms"),
                wall_pair_over_ms=med("wall_pair_over_ms"),
                wall_max_itl_ms=med("wall_max_itl_ms"),
            )
        )
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    args = ap.parse_args()
    all_rows = []
    for d in sorted(glob.glob(f"{args.run_dir}/shapes/*/")):
        if not os.path.exists(f"{d}/meta.json"):
            continue
        rows = analyze_shape(d)
        all_rows += rows
    all_rows.sort(key=lambda r: (r["B"], r["L"], r["p"]))
    hdr = (
        f"{'B':>3} {'L':>6} {'p':>5} {'n':>2} {'ctx':>6} | {'dec':>6} {'mix':>6} {'+gpu':>6} {'+gpu%':>6}"
        f" | {'itl':>6} {'+pair':>6} {'maxitl':>6}"
    )
    print("GPU columns from FPM spans (ms); wall columns from FPM receive times (ms)")
    print(hdr)
    for r in all_rows:
        print(
            f"{r['B']:>3} {r['L']:>6} {r['p']:>5} {r['n']:>2} {r['ctx']:>6.0f} | {r['decode_ms']:>6.2f} "
            f"{r['mixed_ms']:>6.2f} {r['gpu_over_ms']:>6.2f} {100 * r['gpu_over_ms'] / r['decode_ms']:>6.1f}"
            f" | {r['itl_ms']:>6.2f} {r['wall_pair_over_ms']:>6.2f} {r['wall_max_itl_ms']:>6.2f}"
        )
    with open(f"{args.run_dir}/overhead.csv", "w") as f:
        f.write(",".join(all_rows[0].keys()) + "\n")
        for r in all_rows:
            f.write(",".join(str(v) for v in r.values()) + "\n")


if __name__ == "__main__":
    main()
