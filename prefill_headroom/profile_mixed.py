"""Capture torch-profiler traces of decode-only and mixed steps.

For each (B, p): start B decoding requests at context L, start the profiler
for --num-steps forwards, and inject p-token probes (max_new_tokens=1) every
--gap decode steps so the trace holds both DECODE bs=B and MIXED bs=B+1 steps.
Traces land in <run_dir>/profiles/B{B}_L{L}_p{p}/.
"""

import argparse
import asyncio
import glob
import os
import random
import sys
import time

import aiohttp

sys.path.insert(0, os.path.dirname(__file__))
from probe import probe_req, rand_ids, stream_req, wait_tokens  # noqa: E402


async def profile_one(args, B, L, p, rng):
    url = f"http://127.0.0.1:{args.port}"
    out_dir = os.path.abspath(f"{args.run_dir}/profiles/B{B}_L{L}_p{p}")
    os.makedirs(out_dir, exist_ok=True)
    conn = aiohttp.TCPConnector(limit=0)
    async with aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=None), connector=conn
    ) as s:
        streams = [[] for _ in range(B)]
        tasks = [
            asyncio.create_task(
                stream_req(
                    s,
                    url,
                    rand_ids(L, rng),
                    2000,
                    streams[i],
                    f"prof{B}_{L}_{p}_{i}_{time.time()}",
                )
            )
            for i in range(B)
        ]
        for st in streams:
            await wait_tokens(st, 3)
        ref = streams[0]
        await wait_tokens(ref, ref[-1][1] + 20)
        async with s.post(
            url + "/start_profile",
            json=dict(
                output_dir=out_dir,
                num_steps=args.num_steps,
                activities=["CPU", "GPU"],
                profile_prefix=f"B{B}_p{p}",
            ),
        ) as r:
            print(await r.text(), flush=True)
        for _ in range(args.num_probes):
            await wait_tokens(ref, ref[-1][1] + args.gap)
            await probe_req(s, url, rand_ids(p, rng))
        await wait_tokens(ref, ref[-1][1] + args.num_steps)  # profiler stops by itself
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
    for _ in range(120):  # trace export happens after the last profiled step
        if glob.glob(f"{out_dir}/*.json.gz") or glob.glob(f"{out_dir}/*.json"):
            break
        await asyncio.sleep(1)
    await asyncio.sleep(5)
    print(f"[B={B} L={L} p={p}] -> {os.listdir(out_dir)}", flush=True)


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--port", type=int, default=30000)
    ap.add_argument(
        "--cases", required=True, help="BxLxp list, e.g. 1x4096x1,32x4096x128"
    )
    ap.add_argument("--num-steps", type=int, default=60)
    ap.add_argument("--num-probes", type=int, default=5)
    ap.add_argument("--gap", type=int, default=6)
    args = ap.parse_args()
    rng = random.Random(1)
    for case in args.cases.split(","):
        B, L, p = (int(x) for x in case.split("x"))
        await profile_one(args, B, L, p, rng)


if __name__ == "__main__":
    asyncio.run(main())
