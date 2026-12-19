"""Break decode-only vs mixed steps down by kernel category from a torch trace.

A step is a GPU-side `step[...]` span (gpu_user_annotation); its kernels are
those starting inside it. Per step: span, busy (union of kernel intervals),
idle = span - busy, and GPU time per kernel category. Prints the median step
of each kind and the per-kernel-name delta between MIXED and DECODE.
"""

import argparse
import collections
import glob
import gzip
import json
import re
import statistics as st

CATEGORIES = [
    (
        "gdn",
        r"chunk_|gated_delta|delta_rule|fused_recurrent|solve_tril|kkt|_wy|fwd_h|fwd_o|causal_conv1d|conv1d|l2norm|gdn|cumsum|recompute",
    ),
    ("norm", r"norm|RMSNorm"),
    ("attn", r"flash::|flash_fwd|fmha|attn|FlashAttn|mha"),
    ("gemm", r"gemm|cutlass|xmma|nvjet|cublas|matmul|wgmma|Gemm|splitK|sm90_|sm80_"),
    ("act", r"silu|act_and_mul|gelu|sigmoid"),
    ("rope", r"rope|rotary"),
    ("sample", r"sampl|softmax|argmax|topk|top_k|top_p|logit"),
    (
        "copy/index",
        r"copy|index|cat_|Cat|elementwise|fill|scatter|gather|memcpy|memset|reduce|where|arange|cumsum",
    ),
]


def category(name):
    for cat, pat in CATEGORIES:
        if re.search(pat, name):
            return cat
    return "other"


def short(name, n=70):
    name = re.sub(r"<.*", "", name.replace("void ", ""))
    return name[:n]


def union_len(intervals):
    total, end = 0.0, -1.0
    for s, e in sorted(intervals):
        if e <= end:
            continue
        total += e - max(s, end)
        end = e
    return total


def load_steps(path):
    ev = json.load(gzip.open(path))["traceEvents"]
    spans = sorted(
        (
            e
            for e in ev
            if e.get("cat") == "gpu_user_annotation"
            and e.get("name", "").startswith("step[")
        ),
        key=lambda e: e["ts"],
    )
    kernels = sorted(
        (e for e in ev if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")),
        key=lambda e: e["ts"],
    )
    steps, k = [], 0
    for sp in spans:
        t0, t1 = sp["ts"], sp["ts"] + sp["dur"]
        while k < len(kernels) and kernels[k]["ts"] < t0:
            k += 1
        ks = []
        j = k
        while j < len(kernels) and kernels[j]["ts"] < t1:
            ks.append(kernels[j])
            j += 1
        steps.append(dict(name=sp["name"], span=sp["dur"] / 1e3, kernels=ks))
    return steps


def summarize(step):
    ks = step["kernels"]
    by_cat = collections.Counter()
    by_name = collections.Counter()
    cnt_name = collections.Counter()
    for e in ks:
        cnt_name[short(e["name"])] += 1
        by_cat[category(e["name"])] += e["dur"] / 1e3
        by_name[short(e["name"])] += e["dur"] / 1e3
    busy = union_len([(e["ts"], e["ts"] + e["dur"]) for e in ks]) / 1e3
    return dict(
        span=step["span"],
        busy=busy,
        idle=step["span"] - busy,
        n=len(ks),
        by_cat=by_cat,
        by_name=by_name,
        cnt_name=cnt_name,
    )


def median_summary(sums):
    cats = set().union(*(s["by_cat"] for s in sums))
    names = set().union(*(s["by_name"] for s in sums))
    return dict(
        count=len(sums),
        span=st.median(s["span"] for s in sums),
        busy=st.median(s["busy"] for s in sums),
        idle=st.median(s["idle"] for s in sums),
        n=st.median(s["n"] for s in sums),
        by_cat={c: st.median(s["by_cat"].get(c, 0.0) for s in sums) for c in cats},
        by_name={
            nm: st.median(s["by_name"].get(nm, 0.0) for s in sums) for nm in names
        },
        cnt_name={
            nm: st.median(s["cnt_name"].get(nm, 0) for s in sums) for nm in names
        },
    )


def analyze(path, top):
    steps = load_steps(path)
    kinds = collections.defaultdict(list)
    for s in steps[1:-1]:  # first/last may be cut by profiler start/stop
        kinds[s["name"].split(" ")[0] + "]"].append(summarize(s))
    dec = median_summary(kinds["step[DECODE]"])
    mix = median_summary(kinds["step[MIXED]"])
    print(
        f"== {path.split('/')[-2]}: {dec['count']} decode steps, {mix['count']} mixed steps"
    )
    print(f"{'':12} {'decode':>8} {'mixed':>8} {'delta':>8}")
    for key in ("span", "busy", "idle", "n"):
        print(f"{key:12} {dec[key]:>8.2f} {mix[key]:>8.2f} {mix[key] - dec[key]:>8.2f}")
    cats = sorted(
        set(dec["by_cat"]) | set(mix["by_cat"]),
        key=lambda c: -(mix["by_cat"].get(c, 0) - dec["by_cat"].get(c, 0)),
    )
    for c in cats:
        d, m = dec["by_cat"].get(c, 0.0), mix["by_cat"].get(c, 0.0)
        print(f"  {c:10} {d:>8.2f} {m:>8.2f} {m - d:>8.2f}")
    deltas = sorted(
        (
            (
                mix["by_name"].get(n, 0) - dec["by_name"].get(n, 0),
                n,
                dec["by_name"].get(n, 0),
                mix["by_name"].get(n, 0),
                dec["cnt_name"].get(n, 0),
                mix["cnt_name"].get(n, 0),
            )
            for n in set(dec["by_name"]) | set(mix["by_name"])
        ),
        reverse=True,
    )
    print(f"  top kernel deltas (ms per step, launches per step): decode -> mixed")
    for dlt, n, d, m, cd, cm in deltas[:top]:
        print(
            f"    {dlt:>7.2f}  {d:>7.2f} -> {m:>7.2f}  x{cd:>4.0f} -> x{cm:>4.0f}  [{category(n)}] {n}"
        )
    print()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--top", type=int, default=15)
    args = ap.parse_args()
    for path in sorted(glob.glob(f"{args.run_dir}/profiles/*/*.json.gz")):
        analyze(path, args.top)


if __name__ == "__main__":
    main()
