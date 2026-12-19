"""Steady-state check of a prefill-headroom operating point.

Launch the server with --chunked-prefill-size B+p so every mixed step carries
p prefill tokens once B requests are decoding. B decode streams run alone for a
baseline phase, then long prompts (max_new_tokens=1, kept `inflight` deep) are
fed continuously. Reports decode ITL (client token gaps), GPU step time and
the prefill tokens/s actually absorbed.
"""

import argparse
import asyncio
import json
import os
import random
import statistics as st
import time

import aiohttp
from probe import FpmCollector, rand_ids, stream_req


def _itl_ms(streams, t0, t1):
    gaps = []
    for times in streams:
        ts = [t for t, _ in times if t0 <= t <= t1]
        gaps += [(b - a) * 1e3 for a, b in zip(ts, ts[1:])]
    return gaps


def _pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))]


def _summ(fpm, streams, t0, t1, B):
    # Decode rows can exceed B by one: a finished prompt's single output token.
    recs = [r for r in fpm if t0 <= r["t_recv"] <= t1 and r["n_decode"] >= B]
    gaps = _itl_ms(streams, t0, t1)
    if not recs or not gaps:
        return dict(steps=len(recs))
    return dict(
        steps=len(recs),
        step_gpu_ms=st.mean(r["gpu_s"] for r in recs) * 1e3,
        prefill_tok_per_step=st.mean(r["prefill_tokens"] for r in recs),
        mixed_frac=sum(r["prefill_tokens"] > 0 for r in recs) / len(recs),
        prefill_tok_s=sum(r["prefill_tokens"] for r in recs) / (t1 - t0),
        itl_mean_ms=st.mean(gaps),
        itl_p50_ms=_pct(gaps, 0.5),
        itl_p90_ms=_pct(gaps, 0.9),
        itl_p99_ms=_pct(gaps, 0.99),
        ctx=st.mean(r["decode_kv"] for r in recs) / B,
    )


async def main(args):
    url = f"http://127.0.0.1:{args.port}"
    rng = random.Random(args.seed)
    fpm = FpmCollector(open(args.fpm_endpoint).read().strip() + ".0")
    streams = [[] for _ in range(args.B)]
    timeout = aiohttp.ClientTimeout(total=None)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        tasks = [
            asyncio.create_task(
                stream_req(
                    session, url, rand_ids(args.L, rng), args.max_new, s, f"s{i}"
                )
            )
            for i, s in enumerate(streams)
        ]
        while min(len(s) for s in streams) < 5:
            await asyncio.sleep(0.2)
        fpm.drain()
        t_b0 = time.time()
        await asyncio.sleep(args.baseline_s)
        t_b1 = time.time()

        stop = False
        done_tokens = []
        pending = set()
        base_itl_s = st.mean(_itl_ms(streams, t_b0, t_b1)) / 1e3

        async def one_prompt():
            payload = dict(
                input_ids=rand_ids(args.prompt_len, rng),
                sampling_params=dict(max_new_tokens=1, temperature=0),
            )
            async with session.post(url + "/generate", json=payload) as resp:
                await resp.json()
            done_tokens.append((time.time(), args.prompt_len))

        async def paced_feeder():
            # One prompt every duty_k decode steps; each rides one mixed step.
            nxt = time.time()
            while not stop:
                task = asyncio.create_task(one_prompt())
                pending.add(task)
                task.add_done_callback(pending.discard)
                nxt += args.duty_k * base_itl_s
                await asyncio.sleep(max(0.0, nxt - time.time()))

        async def feeder():
            while not stop:
                payload = dict(
                    input_ids=rand_ids(args.prompt_len, rng),
                    sampling_params=dict(max_new_tokens=1, temperature=0),
                )
                async with session.post(url + "/generate", json=payload) as resp:
                    await resp.json()
                done_tokens.append((time.time(), args.prompt_len))

        if args.duty_k > 0:
            feeders = [asyncio.create_task(paced_feeder())]
        else:
            feeders = [asyncio.create_task(feeder()) for _ in range(args.inflight)]
        await asyncio.sleep(args.warmup_s)
        t_p0 = time.time()
        await asyncio.sleep(args.mixed_s)
        t_p1 = time.time()
        stop = True
        records = fpm.drain()
        for t in tasks + feeders + list(pending):
            t.cancel()
        await asyncio.gather(*tasks, *feeders, *pending, return_exceptions=True)
    fpm.stop()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(os.path.join(os.path.dirname(args.out), "fpm.jsonl"), "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    with open(os.path.join(os.path.dirname(args.out), "phases.json"), "w") as f:
        json.dump(dict(baseline=[t_b0, t_b1], mixed=[t_p0, t_p1]), f)

    out = dict(
        B=args.B,
        L=args.L,
        p=args.p,
        prompt_len=args.prompt_len,
        baseline=_summ(records, streams, t_b0, t_b1, args.B),
        mixed=_summ(records, streams, t_p0, t_p1, args.B),
        prompts_done_tok_s=sum(n for t, n in done_tokens if t_p0 <= t <= t_p1)
        / (t_p1 - t_p0),
    )
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=30000)
    ap.add_argument("--fpm-endpoint", required=True)
    ap.add_argument("--B", type=int, required=True)
    ap.add_argument("--L", type=int, required=True)
    ap.add_argument("--p", type=int, required=True, help="label only; set by server")
    ap.add_argument("--prompt-len", type=int, default=8192)
    ap.add_argument("--inflight", type=int, default=2)
    ap.add_argument("--max-new", type=int, default=4000)
    ap.add_argument("--baseline-s", type=float, default=8)
    ap.add_argument("--warmup-s", type=float, default=3)
    ap.add_argument("--mixed-s", type=float, default=25)
    ap.add_argument(
        "--duty-k",
        type=float,
        default=0,
        help=">0: send one prompt_len prompt every duty_k baseline ITLs",
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    asyncio.run(main(ap.parse_args()))
