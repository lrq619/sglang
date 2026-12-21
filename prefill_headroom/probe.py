"""Prefill-headroom probe: how much does adding p prefill tokens to a decode
batch of shape (B requests, context L) slow the step down?

For each shape: start B streaming requests with an L-token prompt that keep
decoding, wait for steady state, then inject single prefill probes of p tokens
(max_new_tokens=1, so each probe rides exactly one mixed step). Per-step GPU
time and batch composition come from the server's ForwardPassMetrics (FPM)
ZMQ stream; client-side token arrival times give a wall-clock ITL check.

Raw data per shape goes to <run_dir>/shapes/B{B}_L{L}/{fpm,probes,streams}.jsonl;
analyze.py turns it into the overhead table.
"""

import argparse
import asyncio
import json
import os
import random
import threading
import time

import aiohttp
import zmq

from sglang.srt.observability.forward_pass_metrics import decode as fpm_decode

VOCAB_LO, VOCAB_HI = 1000, 100000


class FpmCollector:
    def __init__(self, endpoint: str):
        self.ctx = zmq.Context.instance()
        self.sock = self.ctx.socket(zmq.SUB)
        self.sock.setsockopt(zmq.SUBSCRIBE, b"")
        self.sock.setsockopt(zmq.RCVTIMEO, 200)
        self.sock.connect(endpoint)
        self.records = []
        self._stop = False
        self._lock = threading.Lock()
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()

    def _run(self):
        while not self._stop:
            try:
                frames = self.sock.recv_multipart()
            except zmq.Again:
                continue
            m = fpm_decode(frames[-1])  # (topic, seq, payload)
            s = m.scheduled_requests
            rec = dict(
                t_recv=time.time(),
                counter=m.counter_id,
                gpu_s=m.wall_time,
                n_prefill_reqs=s.num_prefill_requests,
                prefill_tokens=s.sum_prefill_tokens,
                prefill_kv=s.sum_prefill_kv_tokens,
                n_decode=s.num_decode_requests,
                decode_kv=s.sum_decode_kv_tokens,
            )
            with self._lock:
                self.records.append(rec)

    def drain(self):
        with self._lock:
            out, self.records = self.records, []
        return out

    def stop(self):
        self._stop = True
        self.t.join()


def rand_ids(n, rng):
    return [rng.randint(VOCAB_LO, VOCAB_HI) for _ in range(n)]


async def stream_req(session, url, ids, max_new, times, rid):
    payload = dict(
        input_ids=ids,
        sampling_params=dict(max_new_tokens=max_new, ignore_eos=True, temperature=0),
        stream=True,
        rid=rid,
    )
    async with session.post(url + "/generate", json=payload) as resp:
        async for line in resp.content:
            line = line.strip()
            if not line.startswith(b"data:") or line == b"data: [DONE]":
                continue
            t = time.time()
            d = json.loads(line[5:])
            times.append((t, d["meta_info"]["completion_tokens"]))


async def probe_req(session, url, ids):
    payload = dict(
        input_ids=ids,
        sampling_params=dict(max_new_tokens=1, ignore_eos=True, temperature=0),
    )
    t0 = time.time()
    async with session.post(url + "/generate", json=payload) as resp:
        await resp.json()
    return t0, time.time()


async def wait_tokens(times, n, timeout=600):
    t0 = time.time()
    while (times[-1][1] if times else 0) < n:
        if time.time() - t0 > timeout:
            raise TimeoutError(f"stream stuck at {times[-1] if times else None}")
        await asyncio.sleep(0.002)


async def run_shape(args, B, L, fpm, rng, out_dir):
    url = f"http://127.0.0.1:{args.port}"
    probe_lens = [p for p in args.probe_lens if p <= args.chunk - B]
    if args.chunk - B not in probe_lens:
        probe_lens.append(args.chunk - B)  # the full mixed-chunk budget
    n_probe_steps = (
        len(probe_lens) * args.reps * (args.gap + 8)
    )  # a probe round trip spans a few decode steps
    # Mixed chunking decodes the early streams on every prefill step of the
    # later ones, so those steps come out of the same token budget.
    n_fill_steps = -(-B * L // (args.chunk - B))
    max_new = n_fill_steps + args.baseline_steps + n_probe_steps + args.extra_steps
    os.makedirs(out_dir, exist_ok=True)
    fpm.drain()

    timeout = aiohttp.ClientTimeout(total=None)
    conn = aiohttp.TCPConnector(limit=0)
    async with aiohttp.ClientSession(timeout=timeout, connector=conn) as session:
        streams = [[] for _ in range(B)]
        tasks = [
            asyncio.create_task(
                stream_req(
                    session,
                    url,
                    rand_ids(L, rng),
                    max_new,
                    streams[i],
                    f"dec{B}_{L}_{i}_{time.time()}",
                )
            )
            for i in range(B)
        ]
        # steady state: every request decoding
        for s in streams:
            await wait_tokens(s, 3)
        t_steady = time.time()
        ref = streams[0]
        await wait_tokens(ref, ref[-1][1] + args.baseline_steps)
        t_probe_start = time.time()

        probes = []
        order = [p for _ in range(args.reps) for p in probe_lens]
        rng.shuffle(order)
        for p in order:
            await wait_tokens(ref, ref[-1][1] + args.gap)
            t_send, t_done = await probe_req(session, url, rand_ids(p, rng))
            probes.append(dict(p=p, t_send=t_send, t_done=t_done))
        await wait_tokens(ref, ref[-1][1] + args.gap)
        t_end = time.time()
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    await asyncio.sleep(2.0)  # let the aborts land and FPM flush
    recs = fpm.drain()
    with open(f"{out_dir}/fpm.jsonl", "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    with open(f"{out_dir}/probes.jsonl", "w") as f:
        for r in probes:
            f.write(json.dumps(r) + "\n")
    with open(f"{out_dir}/streams.jsonl", "w") as f:
        for s in streams:
            f.write(json.dumps(s) + "\n")
    meta = dict(
        B=B,
        L=L,
        probe_lens=probe_lens,
        reps=args.reps,
        gap=args.gap,
        t_steady=t_steady,
        t_probe_start=t_probe_start,
        t_end=t_end,
    )
    with open(f"{out_dir}/meta.json", "w") as f:
        json.dump(meta, f)
    print(
        f"[B={B} L={L}] {len(recs)} fpm records, {len(probes)} probes, "
        f"{t_end - t_steady:.1f}s",
        flush=True,
    )


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--port", type=int, default=30000)
    ap.add_argument("--shapes", required=True, help="e.g. 1x1024,16x4096")
    ap.add_argument("--probe-lens", default="1,8,32,128,256,512,1024")
    ap.add_argument("--chunk", type=int, default=2048)
    ap.add_argument("--reps", type=int, default=6)
    ap.add_argument("--gap", type=int, default=6, help="decode steps between probes")
    ap.add_argument("--baseline-steps", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--extra-steps", type=int, default=200, help="decode budget past the estimate"
    )
    args = ap.parse_args()
    args.probe_lens = [int(x) for x in args.probe_lens.split(",")]
    endpoint = open(f"{args.run_dir}/servers/fpm_endpoint.txt").read().strip() + ".0"
    fpm = FpmCollector(endpoint)
    rng = random.Random(args.seed)
    for shape in args.shapes.split(","):
        B, L = (int(x) for x in shape.split("x"))
        await run_shape(args, B, L, fpm, rng, f"{args.run_dir}/shapes/B{B}_L{L}")
    fpm.stop()


if __name__ == "__main__":
    asyncio.run(main())
