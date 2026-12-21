"""Capture torch-profiler traces of steady mixed steps: B decode streams at
context L, with the chunk budget pinned to B + p and a prefill queue kept full
(p=0 means decode only). One trace directory per (B, L, p).
"""

import argparse
import asyncio
import glob
import os
import random
import time

import aiohttp
from mixed_power import prefill_feeder, set_chunk
from probe import FpmCollector, rand_ids, stream_req, wait_tokens


async def capture(session, url, out_dir, label, num_steps):
    os.makedirs(out_dir, exist_ok=True)
    body = dict(
        output_dir=out_dir,
        num_steps=num_steps,
        activities=["CPU", "GPU"],
        with_stack=False,
        record_shapes=False,
        profile_prefix=label,
    )
    async with session.post(url + "/start_profile", json=body) as resp:
        await resp.read()
    t0 = time.time()
    while not glob.glob(f"{out_dir}/{label}*.trace.json*"):
        if time.time() - t0 > 300:
            raise TimeoutError(f"no trace for {label}")
        await asyncio.sleep(1.0)
    await asyncio.sleep(3.0)  # let the writer finish the file
    print(f"[{label}] trace in {out_dir}", flush=True)


async def run_case(args, B, L, ps, rng, fpm):
    url = f"http://127.0.0.1:{args.port}"
    n_fill_steps = -(-B * L // (args.chunk - B))
    max_new = n_fill_steps + len(ps) * 400 + 1000
    timeout = aiohttp.ClientTimeout(total=None)
    conn = aiohttp.TCPConnector(limit=0)
    async with aiohttp.ClientSession(timeout=timeout, connector=conn) as session:
        await set_chunk(session, url, args.chunk)
        streams = [[] for _ in range(B)]
        tasks = [
            asyncio.create_task(
                stream_req(
                    session, url, rand_ids(L, rng), max_new, streams[i],
                    f"prof{B}_{L}_{i}_{time.time()}",
                )
            )
            for i in range(B)
        ]
        for s in streams:
            await wait_tokens(s, 3, timeout=1800)
        stop = asyncio.Event()
        feeder = None
        for p in ps:
            await set_chunk(session, url, B + p if p > 0 else args.chunk)
            if p > 0 and feeder is None:
                feeder = asyncio.create_task(
                    prefill_feeder(session, url, rng, args.prefill_len, 3, stop)
                )
            await asyncio.sleep(1.0)
            fpm.drain()
            await asyncio.sleep(args.settle_s)
            recs = [r for r in fpm.drain() if r["n_decode"] >= B]
            gpu = sorted(r["gpu_s"] * 1e3 for r in recs)
            span = recs[-1]["t_recv"] - recs[0]["t_recv"] if len(recs) > 1 else 0
            print(
                f"[B={B} L={L} p={p}] before capture: {len(recs)} steps, FPM gpu p50 "
                f"{gpu[len(gpu) // 2] if gpu else 0:.2f} ms, step interval "
                f"{1e3 * span / max(len(recs) - 1, 1):.2f} ms",
                flush=True,
            )
            label = f"B{B}_L{L}_p{p}{args.tag}"
            await capture(
                session, url, os.path.abspath(f"{args.out}/{label}"), label,
                args.num_steps,
            )
        stop.set()
        await set_chunk(session, url, args.chunk)
        if feeder is not None:
            await asyncio.wait_for(feeder, timeout=120)
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
    await asyncio.sleep(5.0)


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--port", type=int, default=30000)
    ap.add_argument("--cases", required=True, help="BxL:p1,p2;BxL:p1 (p=0 decode only)")
    ap.add_argument("--chunk", type=int, default=2048)
    ap.add_argument("--prefill-len", type=int, default=4096)
    ap.add_argument("--settle-s", type=float, default=3.0)
    ap.add_argument("--num-steps", type=int, default=12)
    ap.add_argument("--run-dir", required=True, help="server run dir with fpm_endpoint.txt")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    rng = random.Random(1)
    endpoint = open(f"{args.run_dir}/servers/fpm_endpoint.txt").read().strip() + ".0"
    fpm = FpmCollector(endpoint)
    for case in args.cases.split(";"):
        shape, ps = case.split(":")
        B, L = (int(x) for x in shape.split("x"))
        await run_case(args, B, L, [int(x) for x in ps.split(",")], rng, fpm)


if __name__ == "__main__":
    asyncio.run(main())
