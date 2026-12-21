"""Profile ITL(L, B, p) on one long-lived server.

For each per-request context ctx, keep B decode streams alive and grow B
(1, 2, 4, ...), so every context is filled only once. At each B:

  * pure decode steps                       -> ITL(L, B, 0)
  * for each p: mixed_prefill_tokens=p and one prompt of p*K tokens
    (max_new_tokens=1), i.e. exactly K mixed steps of p prefill tokens
                                             -> ITL(L, B, p)
  * mixed_prefill_tokens=-1 (prefill interrupts decode) at a few chunk
    sizes c, one prompt of c*K_NM tokens     -> prefill-only step time T(c)

Every ForwardPassMetrics step is written to <out>/fpm.jsonl; analysis
classifies steps by content (prefill tokens, decode rows), not by phase.
"""

import argparse
import asyncio
import json
import os
import random
import time

import aiohttp
from probe import FpmCollector, rand_ids

P_GRID = [
    1,
    2,
    4,
    8,
    16,
    24,
    32,
    48,
    64,
    96,
    128,
    192,
    256,
    384,
    512,
    768,
    1024,
    1536,
    2048,
]
NONMIXED_CHUNKS = [256, 512, 1024, 2048]


async def set_state(session, url, **kv):
    async with session.post(url + "/set_internal_state", json={"server_args": kv}) as r:
        out = await r.json()
    assert all(x is True or (isinstance(x, dict) and x.get("updated")) for x in out), (
        kv,
        out,
    )


async def decode_stream(session, url, ids, max_new):
    payload = dict(
        input_ids=ids,
        stream=True,
        sampling_params=dict(max_new_tokens=max_new, ignore_eos=True, temperature=0),
    )
    async with session.post(url + "/generate", json=payload) as resp:
        async for _ in resp.content.iter_any():
            pass


async def one_prefill(session, url, n, rng):
    payload = dict(
        input_ids=rand_ids(n, rng),
        sampling_params=dict(max_new_tokens=1, ignore_eos=True, temperature=0),
    )
    async with session.post(url + "/generate", json=payload) as resp:
        await resp.read()


class Recorder:
    def __init__(self, collector, path):
        self.c, self.f, self.recent = collector, open(path, "a"), []

    def pump(self, **tags):
        recs = self.c.drain()
        for r in recs:
            r.update(tags)
            self.f.write(json.dumps(r) + "\n")
        self.f.flush()
        self.recent = (self.recent + recs)[-64:]
        return recs

    async def wait_steps(self, n, pred, timeout, **tags):
        """Wait until n consecutive new records satisfy pred."""
        run, t0 = 0, time.time()
        while time.time() - t0 < timeout:
            for r in self.pump(**tags):
                run = run + 1 if pred(r) else 0
                if run >= n:
                    return True
            await asyncio.sleep(0.05)
        return False


async def profile_ctx(session, url, rec, ctx, bs_list, args, rng):
    max_new = min(args.max_new, int(args.kv_cap / max(bs_list)) - ctx)
    streams = []
    for B in bs_list:
        tag = dict(ctx=ctx, B=B)
        await set_state(
            session, url, mixed_prefill_tokens=2048, chunked_prefill_size=2048
        )
        t0 = time.time()
        while len(streams) < B:
            streams.append(
                asyncio.create_task(
                    decode_stream(session, url, rand_ids(ctx, rng), max_new)
                )
            )
        pure = lambda r: r["n_decode"] == B and r["prefill_tokens"] == 0
        ok = await rec.wait_steps(
            args.decode_steps, pure, timeout=1800, phase="decode", **tag
        )
        assert ok, f"ctx={ctx} B={B} never reached steady decode"
        print(f"[ctx={ctx} B={B}] steady after {time.time()-t0:.0f}s", flush=True)

        for p in args.p_grid:
            if p > 2048 - B:
                continue
            await set_state(session, url, mixed_prefill_tokens=p)
            await one_prefill(session, url, p * args.k, rng)
            rec.pump(phase=f"mixed{p}", **tag)
        for c in args.nonmixed_chunks:
            await set_state(
                session, url, mixed_prefill_tokens=-1, chunked_prefill_size=c
            )
            await one_prefill(session, url, c * args.k_nonmixed, rng)
            rec.pump(phase=f"nonmixed{c}", **tag)
        await set_state(
            session, url, mixed_prefill_tokens=2048, chunked_prefill_size=2048
        )
        await rec.wait_steps(
            args.decode_steps, pure, timeout=120, phase="decode", **tag
        )
        print(f"[ctx={ctx} B={B}] done in {time.time()-t0:.0f}s", flush=True)

    for t in streams:
        t.cancel()
    await asyncio.gather(*streams, return_exceptions=True)
    await asyncio.sleep(3)
    rec.pump(phase="drain", ctx=ctx, B=-1)


async def main(args):
    os.makedirs(args.out, exist_ok=True)
    endpoint = (
        open(os.path.join(args.run_dir, "servers/fpm_endpoint.txt")).read().strip()
        + ".0"
    )  # dp rank 0
    rec = Recorder(FpmCollector(endpoint), os.path.join(args.out, "fpm.jsonl"))
    rng = random.Random(args.seed)
    timeout = aiohttp.ClientTimeout(total=None)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        for ctx in args.ctx:
            bs = [b for b in args.bs if b * ctx <= args.fill_cap]
            await profile_ctx(session, args.url, rec, ctx, bs, args, rng)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:30000")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ctx", type=int, nargs="+", required=True)
    ap.add_argument("--bs", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64])
    ap.add_argument("--fill-cap", type=int, default=1_100_000, help="max B*ctx")
    ap.add_argument("--kv-cap", type=int, default=1_650_000, help="KV token budget")
    ap.add_argument("--max-new", type=int, default=8000)
    ap.add_argument("--p-grid", type=int, nargs="+", default=P_GRID)
    ap.add_argument("--nonmixed-chunks", type=int, nargs="*", default=NONMIXED_CHUNKS)
    ap.add_argument("--k", type=int, default=12, help="mixed steps per p")
    ap.add_argument("--k-nonmixed", type=int, default=4)
    ap.add_argument("--decode-steps", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    asyncio.run(main(ap.parse_args()))
