"""The CUDA-graph captured GDN extend (linear/gdn_prefill_graph.py) against the
eager GDNAttnBackend.forward_extend.

One bucket is captured once, then replayed for batches of different shapes:
several sequences, cached prefixes, padding past the batch, chunk-aligned and
unaligned prefix-cache snapshots, and a batch without tracking. Each replay must
match the eager path bit for bit on the output, the conv / SSM state pools and
the track slots, for FP32 and BF16 SSM states.

Untracked trailing 1-token rows (a mixed batch's decode rows) take the
recurrent single-step update instead of the chunked rule, so those batches
match the eager chunked path to rounding, not bit for bit.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.attention.linear.gdn_backend import (
    GDNAttnBackend,
    GDNKernelDispatcher,
)
from sglang.srt.layers.attention.linear.gdn_prefill_graph import (
    RECURRENT_MAX_BUCKET_TOKENS,
    GDNPrefillGraphMetadata,
)
from sglang.srt.layers.attention.linear.kernels.gdn_flashinfer import (
    FlashInferGDNKernel,
)
from sglang.srt.layers.attention.linear.utils import LinearAttnKernelBackend
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpace
from sglang.srt.mem_cache.kv.decl import STATE_PART
from sglang.srt.mem_cache.kv.router import KVLayerRouter
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=90, stage="base-b-kernel-unit", runner_config="1-gpu-small")

HEADS, V_HEADS, HEAD_DIM, CONV = 2, 4, 128, 4
DIM = (2 * HEADS + V_HEADS) * HEAD_DIM
BUCKET, MAX_SEQS = 512, 16
NUM_SLOTS = 48
CHUNK = 64
# Recurrent single steps vs the chunked rule on the same rows: rounding only.
TAIL_TOL = dict(atol=5e-3, rtol=1e-2)


def _layer():
    g = torch.Generator(device="cuda").manual_seed(7)

    def randn(*shape, dtype=torch.bfloat16, scale=0.2):
        return (torch.randn(*shape, generator=g, device="cuda") * scale).to(dtype)

    return SimpleNamespace(
        layer_id=0,
        num_q_heads=HEADS,
        num_k_heads=HEADS,
        num_v_heads=V_HEADS,
        head_q_dim=HEAD_DIM,
        head_k_dim=HEAD_DIM,
        head_v_dim=HEAD_DIM,
        q_dim=HEADS * HEAD_DIM,
        k_dim=HEADS * HEAD_DIM,
        v_dim=V_HEADS * HEAD_DIM,
        conv_weights=randn(DIM, CONV),
        bias=None,
        activation="silu",
        A_log=randn(V_HEADS, dtype=torch.float32),
        dt_bias=randn(V_HEADS, dtype=torch.float32),
    )


def _backend(
    conv_pool, ssm_pool, prefill=LinearAttnKernelBackend.TRITON, chunk_varlen=False
):
    """The production backend on test pools: slot of request i is i + 1."""
    backend = GDNAttnBackend.__new__(GDNAttnBackend)
    backend.state_pool = None
    cache = SimpleNamespace(conv=[conv_pool], temporal=ssm_pool)
    backend.req_to_token_pool = SimpleNamespace(
        get_mamba_indices=lambda req_pool_indices: (req_pool_indices + 1).to(
            torch.int32
        ),
    )
    backend._state_ids = IdSpace(key=("state", None))
    pool = SimpleNamespace(layer_transfer_counter=None, start_layer=0)
    pool.layer_router = KVLayerRouter.from_layer_maps(pool, (), owner="full")
    pool.layer_router.bind_part(
        sub_pool="state",
        part=STATE_PART,
        view=SimpleNamespace(mamba2_layer_cache=lambda layer_id: cache),
        indices={0: 0},
    )
    backend.token_to_kv_pool = pool
    backend.device = torch.device("cuda")
    backend._mamba_chunk_size = CHUNK
    backend.conv_states_shape = conv_pool.shape
    backend.accept_lens_pool = None
    backend.prefill_graph_metadata = None
    backend.runs_chunk_varlen = chunk_varlen
    backend.kernel_dispatcher = GDNKernelDispatcher(
        LinearAttnKernelBackend.TRITON, prefill, LinearAttnKernelBackend.TRITON
    )
    extend_kernel = backend.kernel_dispatcher.extend_kernel
    backend.prefill_graph_max_head_seqs = (
        extend_kernel.graph_max_head_seqs
        if isinstance(extend_kernel, FlashInferGDNKernel)
        else None
    )
    return backend


def _batch(extend_lens, prefix_lens, track=None):
    """A ForwardBatch stand-in. ``track[row] = tracked length`` (from the
    prefix) marks prefix-cache snapshot rows; their track slots follow the
    cache slots (NUM_SLOTS // 2 + row)."""
    bs = len(extend_lens)
    dev = "cuda"
    starts = [sum(extend_lens[:i]) for i in range(bs)]
    batch = SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        logical_forward_mode=ForwardMode.EXTEND,
        batch_size=bs,
        _original_batch_size=None,
        req_pool_indices=torch.arange(bs, device=dev),
        extend_seq_lens=torch.tensor(extend_lens, device=dev),
        extend_prefix_lens=torch.tensor(prefix_lens, device=dev),
        extend_start_loc=torch.tensor(starts, device=dev),
        extend_seq_lens_cpu=list(extend_lens),
        extend_prefix_lens_cpu=list(prefix_lens),
        tbo_parent_token_range=None,
        multi_item_delimiter_indices=None,
        mamba_track_mask=None,
        mamba_track_indices=None,
        mamba_track_seqlens=None,
        mamba_prefill_track_mask_cpu=None,
        mamba_track_seqlens_cpu=None,
    )
    if track is not None:
        mask = [row in track for row in range(bs)]
        track_lens = [prefix_lens[r] + track.get(r, 0) for r in range(bs)]
        batch.mamba_prefill_track_mask_cpu = mask
        batch.mamba_track_seqlens_cpu = track_lens
        batch.mamba_track_mask = torch.tensor(mask, device=dev)
        batch.mamba_track_seqlens = torch.tensor(track_lens, device=dev)
        batch.mamba_track_indices = torch.arange(
            NUM_SLOTS // 2, NUM_SLOTS // 2 + bs, device=dev, dtype=torch.int32
        )

    def aligned_lens():
        lens = batch.mamba_track_seqlens - batch.extend_prefix_lens
        return (lens // CHUNK) * CHUNK

    batch.mamba_track_aligned_lens = aligned_lens
    return batch


@unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
class TestGDNPrefillGraph(CustomTestCase):
    prefill = LinearAttnKernelBackend.TRITON
    chunk_varlen = False
    track = True
    bucket = BUCKET
    max_seqs = MAX_SEQS

    def _setup(self, ssm_dtype):
        self.layer = _layer()
        g = torch.Generator(device="cuda").manual_seed(11)
        self.conv_pool = (
            torch.randn(NUM_SLOTS, DIM, CONV - 1, generator=g, device="cuda") * 0.3
        ).to(torch.bfloat16)
        self.ssm_pool = (
            torch.randn(
                NUM_SLOTS, V_HEADS, HEAD_DIM, HEAD_DIM, generator=g, device="cuda"
            )
            * 0.05
        ).to(ssm_dtype)
        self.backend = _backend(
            self.conv_pool, self.ssm_pool, self.prefill, self.chunk_varlen
        )
        # Static inputs the captured graph reads.
        self.mixed = torch.zeros(BUCKET, DIM, device="cuda", dtype=torch.bfloat16)
        self.a = torch.zeros(BUCKET, V_HEADS, device="cuda", dtype=torch.bfloat16)
        self.b = torch.zeros(BUCKET, V_HEADS, device="cuda", dtype=torch.bfloat16)

    def _fill(self, meta, batch):
        with patch(
            "sglang.srt.layers.attention.linear.gdn_backend.mamba_cache_chunk_size",
            return_value=CHUNK,
        ):
            self.backend._fill_prefill_graph_metadata(
                meta=meta,
                forward_batch=batch,
                cache_indices=self.backend._prefill_graph_cache_indices(batch),
            )
        if batch.mamba_track_indices is None:
            self.assertIsNone(self.backend.state_tracking_indices)
        else:
            torch.testing.assert_close(
                self.backend.state_tracking_indices,
                batch.mamba_track_indices.to(meta.track_dst.dtype),
            )
            self.assertEqual(
                self.backend.state_tracking_indices.data_ptr(),
                meta.track_dst.data_ptr(),
            )

    def _capture(self):
        meta = GDNPrefillGraphMetadata.allocate(
            num_tokens=self.bucket,
            max_seqs_cap=self.max_seqs,
            track=self.track,
            cache_index_dtype=torch.int32,
            device=torch.device("cuda"),
            max_head_seqs_cap=self.backend.prefill_graph_max_head_seqs,
        )
        capture_batch = _batch([self.bucket], [0])
        self._fill(meta, capture_batch)
        snapshot = (self.conv_pool.clone(), self.ssm_pool.clone())

        def run():
            n = self.bucket
            return self.backend.forward_extend(
                self.layer, capture_batch, self.mixed[:n], self.a[:n], self.b[:n]
            )

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            run()  # warmup: Triton compile / autotune outside the capture
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = run()
        # Warmup and capture ran on the pools; restore them.
        self.conv_pool.copy_(snapshot[0])
        self.ssm_pool.copy_(snapshot[1])
        return meta, graph, out

    def _check_replay(self, meta, graph, out, *, lens, prefixes, track, seed):
        batch = _batch(lens, prefixes, track=track)
        total = sum(batch.extend_seq_lens_cpu)
        g = torch.Generator(device="cuda").manual_seed(seed)
        # Fresh requests start from zeroed slots (the pool clears on alloc).
        for row, prefix in enumerate(batch.extend_prefix_lens_cpu):
            if prefix == 0:
                self.conv_pool[row + 1].zero_()
                self.ssm_pool[row + 1].zero_()
        # Garbage past the batch must not leak into anything.
        self.mixed.copy_(torch.randn(BUCKET, DIM, generator=g, device="cuda"))
        self.a.copy_(torch.randn(BUCKET, V_HEADS, generator=g, device="cuda"))
        self.b.copy_(torch.randn(BUCKET, V_HEADS, generator=g, device="cuda"))

        # Eager reference on cloned pools.
        ref_conv, ref_ssm = self.conv_pool.clone(), self.ssm_pool.clone()
        ref_backend = _backend(ref_conv, ref_ssm, self.prefill)
        ref_batch = _batch(lens, prefixes, track=track)
        ref_backend.init_forward_metadata(ref_batch)
        ref_out = ref_backend.forward_extend(
            self.layer,
            ref_batch,
            self.mixed[:total],
            self.a[:total],
            self.b[:total],
        )

        self._fill(meta, batch)
        graph.replay()
        torch.cuda.synchronize()

        self.assertTrue(bool((out[:, total:] == 0).all()), "padded rows not zeroed")
        self.assertTrue(torch.equal(self.conv_pool, ref_conv), "conv pool differs")
        if self._rounding_only(lens=lens, track=track):
            torch.testing.assert_close(out[:, :total], ref_out[:, :total], **TAIL_TOL)
            torch.testing.assert_close(self.ssm_pool, ref_ssm, **TAIL_TOL)
        else:
            self.assertTrue(torch.equal(out[:, :total], ref_out[:, :total]))
            self.assertTrue(torch.equal(self.ssm_pool, ref_ssm), "ssm pool differs")

    def _rounding_only(self, *, lens, track):
        return track is None and lens[-1] == 1

    def _supported(self, ssm_dtype):
        return True

    def test_replays_match_eager(self):
        cases = [
            # (extend lens, prefix lens, track {row: tracked length from prefix}).
            # Tracked lengths are >= one chunk and within the row's extend, as
            # the scheduler sets them; a chunk multiple snapshots the final state.
            ([37, 100, 5, 192], [0, 64, 130, 0], {1: 70, 3: 192}),
            ([self.bucket], [256], {0: 300}),
            (
                [1, 2, 3, 5, 8, 13, 21, 34, 3, 9, 1, 30, 17, 4, 64, 20],
                [0, 5, 0, 64, 0, 3, 0, 128, 0, 0, 7, 0, 0, 1, 0, 64],
                {14: 64},
            ),
            ([200, 11], [0, 0], None),
            ([1], [900], None),
            # Mixed: two prefill rows, then decode rows with cached prefixes.
            ([120, 33] + [1] * 12, [0, 64] + list(range(100, 1300, 100)), None),
            # A tracked batch keeps its 1-token rows in the chunked rule.
            ([100, 1, 1], [0, 10, 20], {0: 64}),
            # Small mixed steps: one short prefill row over decode rows.
            ([16] + [1] * 15, [0] + list(range(50, 800, 50)), None),
            ([7, 1, 1, 1], [300, 64, 65, 1000], None),
            ([self.bucket], [0], None),
            # More decode rows than head-sequence slots.
            ([100] + [1] * 25, [0] + list(range(10, 1260, 50)), None),
        ]
        for ssm_dtype in (torch.float32, torch.bfloat16):
            self._setup(ssm_dtype)
            if not self._supported(ssm_dtype):
                continue
            meta, graph, out = self._capture()
            for i, (lens, prefixes, track) in enumerate(cases):
                if track is not None and not self.track:
                    continue
                if not meta.can_fit(lens):
                    continue
                with self.subTest(ssm_dtype=ssm_dtype, case=i):
                    self._check_replay(
                        meta,
                        graph,
                        out,
                        lens=lens,
                        prefixes=prefixes,
                        track=track,
                        seed=100 + i,
                    )


@unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
class TestGDNPrefillGraphTableAlignment(CustomTestCase):
    """An odd sequence cap (a req pool of odd size) once left rule_cu_seqlens
    4-byte aligned, which the SM90 FlashInfer prefill rejects (8-byte cu_seqlens)."""

    def test_every_table_is_16_byte_aligned(self):
        for num_tokens, max_seqs_cap in [(5, 128), (37, 17), (512, 81), (2048, 127)]:
            meta = GDNPrefillGraphMetadata.allocate(
                num_tokens=num_tokens,
                max_seqs_cap=max_seqs_cap,
                track=False,
                cache_index_dtype=torch.int32,
                device=torch.device("cuda"),
            )
            for name in meta.__struct_fields__:
                table = getattr(meta, name)
                if isinstance(table, torch.Tensor) and table.dtype == torch.int32:
                    with self.subTest(num_tokens=num_tokens, table=name):
                        self.assertEqual(table.data_ptr() % 16, 0)


class TestGDNPrefillGraphHeadSeqCap(CustomTestCase):
    """Only chunked-rule sequences count against the head-sequence cap: a mixed
    step's trailing decode rows run the recurrent tail and must not force the
    whole step out of the graph."""

    def test_decode_rows_do_not_count(self):
        backend = GDNAttnBackend.__new__(GDNAttnBackend)
        backend.prefill_graph_max_head_seqs = 4
        self.assertTrue(backend.prefill_graph_fits([100] + [1] * 60))
        self.assertTrue(backend.prefill_graph_fits([9, 1, 30, 5] + [1] * 60))
        self.assertFalse(backend.prefill_graph_fits([9, 1, 30, 5, 2] + [1] * 3))
        backend.prefill_graph_max_head_seqs = None
        self.assertTrue(backend.prefill_graph_fits([2] * 200))


@unittest.skipUnless(
    torch.cuda.is_available() and torch.cuda.get_device_capability()[0] in (9, 10),
    "the FlashInfer graph extend is SM90/SM100 only",
)
class TestGDNPrefillGraphFlashInfer(TestGDNPrefillGraph):
    """The FlashInfer head kernel in the captured bucket against eager FlashInfer.
    The graph splits off the 1-token tail at any count, eager only from 16 rows,
    so outputs agree to rounding; prefix-cache tracking is unsupported."""

    prefill = LinearAttnKernelBackend.FLASHINFER
    track = False
    # Above the SM90 head-sequence cap, so replays run on its leading views.
    max_seqs = 32

    def _rounding_only(self, *, lens, track):
        return True

    def _supported(self, ssm_dtype):
        kernel = self.backend.kernel_dispatcher.extend_kernel
        # SM90 reads only fp32 pools in place; a bf16 pool keeps the eager break.
        expected = ssm_dtype == torch.float32 or torch.cuda.get_device_capability()[0] == 10
        self.assertEqual(
            kernel.supports_graph_extend(self.ssm_pool), expected, str(ssm_dtype)
        )
        return expected


class TestGDNPrefillGraphRecurrent(TestGDNPrefillGraph):
    """A bucket small enough to run every row token by token in one kernel,
    against the eager chunked rule: outputs agree to rounding."""

    track = False
    bucket = RECURRENT_MAX_BUCKET_TOKENS

    def _rounding_only(self, *, lens, track):
        return True

    def _capture(self):
        meta, graph, out = super()._capture()
        self.assertTrue(meta.runs_recurrent())
        return meta, graph, out


@unittest.skipUnless(
    torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 10,
    "the chunked varlen kernel is SM100 only",
)
class TestGDNPrefillGraphChunkVarlen(TestGDNPrefillGraphRecurrent):
    """The recurrent bucket on the chunked varlen kernel (fp32 pools; bf16 pools
    keep the triton kernel), against the eager chunked rule."""

    chunk_varlen = True


if __name__ == "__main__":
    unittest.main()
