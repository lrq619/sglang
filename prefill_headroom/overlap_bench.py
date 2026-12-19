"""Upper bound on overlapping prefill GEMMs with decode's memory-bound work.

Stream A replays one decode step's memory-bound kernels for Qwen3.8-27B TP=1:
48 GDN single-token state updates (fp32 state pool, read+write in place) and
16 FA3 decode-attention calls. KV is bf16 at half the context length, so the
bytes read match the fp8 KV cache of the real server.
Stream B replays p prefill tokens through the 64 MLP layers (gate_up + down).
Each side is a CUDA graph; overlap gain = T_A + T_B - T_concurrent.
"""

import argparse
import json

import torch
from sgl_kernel.flash_attn import flash_attn_with_kvcache

from sglang.kernels.ops.attention.fla.fused_recurrent import (
    fused_recurrent_gated_delta_rule_update_fwd,
)

DEV = "cuda"
HIDDEN, INTER = 5120, 17408
GDN_LAYERS, ATTN_LAYERS, MLP_LAYERS = 48, 16, 64
GDN_H, GDN_HV, GDN_D = 16, 48, 128
ATTN_HQ, ATTN_HKV, ATTN_D = 24, 4, 256


def timed_graph(fn, iters=20):
    fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    return graph


def time_replay(graphs_streams, iters=20):
    """Median ms of replaying every (graph, stream) pair concurrently."""
    times = []
    for _ in range(iters):
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        main = torch.cuda.current_stream()
        for graph, stream in graphs_streams:
            stream.wait_stream(main)
            with torch.cuda.stream(stream):
                graph.replay()
        for _, stream in graphs_streams:
            main.wait_stream(stream)
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    return sorted(times)[len(times) // 2]


class DecodeWork:
    def __init__(self, B, L):
        self.B = B
        g = torch.Generator(device=DEV).manual_seed(0)
        # One pool per GDN layer, as in the server (B live slots + sink).
        self.pools = [
            torch.zeros(B + 1, GDN_HV, GDN_D, GDN_D, device=DEV)
            for _ in range(GDN_LAYERS)
        ]
        self.slots = torch.arange(1, B + 1, device=DEV, dtype=torch.int32)
        self.cu = torch.arange(B + 1, device=DEV, dtype=torch.int64)
        self.q = torch.randn(
            1, B, GDN_H, GDN_D, device=DEV, dtype=torch.bfloat16, generator=g
        )
        self.v = torch.randn(
            1, B, GDN_HV, GDN_D, device=DEV, dtype=torch.bfloat16, generator=g
        )
        self.gate = -torch.rand(1, B, GDN_HV, device=DEV, generator=g)
        self.beta = torch.rand(1, B, GDN_HV, device=DEV, generator=g)
        kv_len = max(1, L // 2)  # bf16 at L/2 tokens == fp8 bytes at L tokens
        self.k_caches = [
            torch.randn(
                B,
                kv_len,
                ATTN_HKV,
                ATTN_D,
                device=DEV,
                dtype=torch.bfloat16,
                generator=g,
            )
            for _ in range(ATTN_LAYERS)
        ]
        self.v_caches = [torch.randn_like(k) for k in self.k_caches]
        self.aq = torch.randn(
            B, 1, ATTN_HQ, ATTN_D, device=DEV, dtype=torch.bfloat16, generator=g
        )
        self.seqlens = torch.full((B,), kv_len, device=DEV, dtype=torch.int32)
        self.state_bytes = GDN_LAYERS * B * GDN_HV * GDN_D * GDN_D * 4 * 2
        self.kv_bytes = ATTN_LAYERS * 2 * B * kv_len * ATTN_HKV * ATTN_D * 2

    def gdn(self, layer):
        fused_recurrent_gated_delta_rule_update_fwd(
            q=self.q,
            k=self.q,
            v=self.v,
            g=self.gate,
            beta=self.beta,
            scale=GDN_D**-0.5,
            initial_state_source=self.pools[layer],
            initial_state_indices=self.slots,
            cu_seqlens=self.cu,
        )

    def attn(self, layer):
        flash_attn_with_kvcache(
            self.aq,
            self.k_caches[layer],
            self.v_caches[layer],
            cache_seqlens=self.seqlens,
            causal=True,
        )

    def step(self):
        # Hybrid layout: every 4th layer is full attention.
        gdn = attn = 0
        for i in range(GDN_LAYERS + ATTN_LAYERS):
            if i % 4 == 3:
                self.attn(attn)
                attn += 1
            else:
                self.gdn(gdn)
                gdn += 1


class PrefillGemms:
    def __init__(self, p):
        self.w_gate_up = torch.randn(
            2 * INTER, HIDDEN, device=DEV, dtype=torch.bfloat16
        )
        self.w_down = torch.randn(HIDDEN, INTER, device=DEV, dtype=torch.bfloat16)
        self.x = torch.randn(p, HIDDEN, device=DEV, dtype=torch.bfloat16)
        self.h = torch.randn(p, INTER, device=DEV, dtype=torch.bfloat16)
        self.flops = MLP_LAYERS * 2 * p * (self.w_gate_up.numel() + self.w_down.numel())

    def step(self):
        # Same weights each layer: the timing matches 64 distinct layers because
        # each GEMM streams its 535 MB of weights through L2 either way.
        for _ in range(MLP_LAYERS):
            torch.mm(self.x, self.w_gate_up.t())
            torch.mm(self.h, self.w_down.t())


def partitioned_streams(decode_sms):
    """Streams on disjoint SM sets: decode_sms SMs for A, the rest for B."""
    from torch.cuda.green_contexts import GreenContext

    total = torch.cuda.get_device_properties(0).multi_processor_count
    ctx_a = GreenContext.create(num_sms=decode_sms)
    ctx_b = GreenContext.create(num_sms=total - decode_sms)
    return ctx_a.Stream(), ctx_b.Stream(), (ctx_a, ctx_b)


def main(args):
    shapes = [tuple(map(int, s.split("x"))) for s in args.shapes.split(",")]
    ps = [int(p) for p in args.ps.split(",")]
    if args.decode_sms > 0:
        sa, sb, _keep = partitioned_streams(args.decode_sms)
        print(
            f"SM partition: decode {args.decode_sms}, gemm "
            f"{torch.cuda.get_device_properties(0).multi_processor_count - args.decode_sms}"
        )
    else:
        sa, sb = torch.cuda.Stream(), torch.cuda.Stream()
    results = []
    gemm_graphs = {}
    for p in ps:
        work = PrefillGemms(p)
        gemm_graphs[p] = (timed_graph(work.step), work)
    for B, L in shapes:
        dec = DecodeWork(B, L)
        dec_graph = timed_graph(dec.step)
        t_dec = time_replay([(dec_graph, sa)])
        print(
            f"B={B} L={L}: decode memory work {t_dec:.2f} ms "
            f"(state {dec.state_bytes / 1e9:.1f} GB, KV {dec.kv_bytes / 1e9:.1f} GB, "
            f"{(dec.state_bytes + dec.kv_bytes) / t_dec / 1e9:.0f} GB/s)"
        )
        for p in ps:
            g_graph, work = gemm_graphs[p]
            t_gemm = time_replay([(g_graph, sb)])
            t_both = time_replay([(dec_graph, sa), (g_graph, sb)])
            gain = t_dec + t_gemm - t_both
            row = dict(
                B=B,
                L=L,
                p=p,
                decode_sms=args.decode_sms,
                t_decode=t_dec,
                t_gemm=t_gemm,
                t_both=t_both,
                gain=gain,
                hidden_frac=gain / min(t_dec, t_gemm),
                gemm_tflops=work.flops / t_gemm / 1e9,
            )
            results.append(row)
            print(
                f"  p={p:5d}: gemm alone {t_gemm:6.2f} ms ({row['gemm_tflops']:4.0f} TFLOPS)"
                f"  concurrent {t_both:6.2f}  serial {t_dec + t_gemm:6.2f}"
                f"  saved {gain:5.2f} ms = {100 * row['hidden_frac']:3.0f}% of the shorter"
            )
        del dec, dec_graph
        torch.cuda.empty_cache()
    with open(args.out, "w") as f:
        json.dump(results, f, indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--shapes", default="1x4096,32x4096,64x4096,32x16384,16x65536")
    ap.add_argument("--ps", default="32,64,128,256,512,1024")
    ap.add_argument(
        "--decode-sms",
        type=int,
        default=0,
        help=">0: green-context SM partition; 0: plain streams",
    )
    ap.add_argument("--out", required=True)
    main(ap.parse_args())
