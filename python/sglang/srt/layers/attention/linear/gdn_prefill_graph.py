"""GDN extend captured inside breakable prefill CUDA graphs.

Without this module a breakable prefill CUDA graph (BCG) breaks at every GDN
layer and runs the extend chain eagerly: about ten Triton launches plus small
torch ops, roughly a millisecond of host time per layer. The eager chain derives
its launch grids and index tables from host-side sequence lengths
(``prepare_chunk_indices``, ``causal_conv1d_fn``'s ``seq_lens_cpu``, the
prefix-cache track plan); here they come from static per-bucket tables instead,
as in kda_prefill_graph.py:

* ``max_seqs`` sequences (``min(bucket, cap)``; batches with more sequences run
  eagerly, through the runner's replay vote on
  ``AttentionBackend.prefill_cuda_graph_max_batch_size``),
* ``max_head_seqs`` of them in the chunked rule when the kernel launches a grid
  per sequence slot (``max_head_seqs_cap``; batches with more run eagerly through
  the backend's ``can_run_prefill_cuda_graph`` / ``vote_prefill_cuda_graph``),
* ``max_chunks = cdiv(bucket, 64) + max_seqs`` delta-rule chunks,
* ``max_conv_blocks = cdiv(bucket, BLOCK_M) + max_seqs`` conv blocks.

Before every replay ``fill`` rebuilds the tables from the batch's CPU lengths
(one host-to-device copy plus a few device copies, no synchronization). The
captured kernels are the eager ones over fixed grids; padded rows point past
their sequence or carry ``PAD_SLOT_ID`` and return, so every real chunk computes
exactly what the eager break computes.

A mixed batch's decode rows are its trailing 1-token sequences. The chunked
delta rule would pay a whole chunk for each, so the ``rule_*`` tables drop them
(zero length, ``PAD_SLOT_ID``) and the ``tail_*`` tables run them through the
recurrent single-step update instead, one fixed-size row per sequence slot.
"""

from __future__ import annotations

from typing import Optional

import msgspec
import numpy as np
import torch
import triton

from sglang.kernels.ops.mamba.causal_conv1d_triton import (
    CAUSAL_CONV1D_FWD_BLOCK_M,
    PAD_SLOT_ID,
)
from sglang.kernels.ops.mamba.gdn_prefill_track import (
    TRACK_CHUNK_STATE,
    TRACK_FINAL_STATE,
)
from sglang.srt.layers.attention.linear.kda_prefill_graph import KDAPrefillTrackRows

# Delta-rule chunk size of chunk_gated_delta_rule (fla/chunk.py).
GDN_CHUNK_SIZE = 64

# Buckets up to this many tokens run every row token by token in one fused
# kernel (no row is longer than its bucket); larger buckets take the chunked
# rule. Measured on B300: the Triton token loop beats the chunked chain up to
# about 20 prefill tokens per row.
RECURRENT_MAX_BUCKET_TOKENS = 32

# Every table in ``packed`` starts on a 16-byte boundary.
_TABLE_ALIGN_INTS = 4


def chunk_o_block_size(num_tokens: int) -> int:
    """chunk_fwd_o's chunk size for a varlen batch of ``num_tokens`` rows."""
    return min(GDN_CHUNK_SIZE, max(16, triton.next_power_of_2(num_tokens)))


def buckets_keep_chunk_o_block_size(capture_num_tokens: list[int]) -> bool:
    """Whether every batch replays with the chunk_fwd_o chunk size its eager
    break uses: the break runs on the real token count, the graph on the bucket."""
    buckets = sorted(capture_num_tokens)
    for n in range(1, GDN_CHUNK_SIZE + 1):
        bucket = next((b for b in buckets if b >= n), None)
        if bucket is not None and chunk_o_block_size(bucket) != chunk_o_block_size(n):
            return False
    return True


class GDNPrefillGraphMetadata(msgspec.Struct, frozen=True):
    """Static per-bucket tables read by the captured GDN extend."""

    num_tokens: int
    max_seqs: int
    # Sequence slots the chunked rule launches over; head_* views cover them.
    max_head_seqs: int
    max_chunks: int
    max_conv_blocks: int
    # Allocates and records the prefix-cache snapshot copies.
    track: bool

    # One int32 device buffer, refreshed by a single copy, and its views.
    packed: torch.Tensor
    cu_seqlens: torch.Tensor  # [max_seqs + 1]
    chunk_indices: torch.Tensor  # [max_chunks, 2] (seq, chunk), sequence-major
    chunk_offsets: torch.Tensor  # [max_seqs + 1]
    conv_block_table: torch.Tensor  # [max_conv_blocks, 2] (seq, block)
    track_mode: torch.Tensor  # [max_seqs]
    track_h_row: torch.Tensor  # [max_seqs] row of the per-chunk states h
    track_conv_start: torch.Tensor  # [max_seqs]
    num_logical_tokens: torch.Tensor  # [1]
    num_seqs: torch.Tensor  # [1]
    # The chunked delta rule's view: trailing 1-token rows are zero length.
    rule_cu_seqlens: torch.Tensor  # [max_seqs + 1]
    rule_chunk_indices: torch.Tensor  # [max_chunks, 2]
    rule_chunk_offsets: torch.Tensor  # [max_seqs + 1]
    # Recurrent tail: row r is the r-th trailing 1-token sequence, empty past them.
    tail_cu_seqlens: torch.Tensor  # [max_seqs + 1]
    tail_token_mask: torch.Tensor  # [num_tokens], 1 on the tail rows' tokens
    host: np.ndarray  # int32 staging for `packed`

    # Filled on the device from the batch.
    cache_indices: torch.Tensor  # [max_seqs], PAD_SLOT_ID past the batch
    has_initial_state: torch.Tensor  # [max_seqs] bool
    track_dst: torch.Tensor  # [max_seqs] int64
    rule_cache_indices: torch.Tensor  # [max_seqs], PAD_SLOT_ID on tail rows too
    tail_slots: torch.Tensor  # [max_seqs], PAD_SLOT_ID past the tail

    # Leading views of rule_cu_seqlens / rule_cache_indices for a kernel whose
    # grid grows with its sequence slots (the SM90 FlashInfer GDN prefill).
    head_cu_seqlens: torch.Tensor  # [max_head_seqs + 1]
    head_cache_indices: torch.Tensor  # [max_head_seqs]

    @classmethod
    def allocate(
        cls,
        *,
        num_tokens: int,
        max_seqs_cap: int,
        track: bool,
        cache_index_dtype: torch.dtype,
        device: torch.device,
        max_head_seqs_cap: Optional[int] = None,
    ) -> GDNPrefillGraphMetadata:
        max_seqs = max(1, min(num_tokens, max_seqs_cap))
        max_head_seqs = (
            max_seqs if max_head_seqs_cap is None else min(max_seqs, max_head_seqs_cap)
        )
        rule_cache_indices = torch.full(
            (max_seqs,), PAD_SLOT_ID, dtype=cache_index_dtype, device=device
        )
        max_chunks = triton.cdiv(num_tokens, GDN_CHUNK_SIZE) + max_seqs
        max_conv_blocks = triton.cdiv(num_tokens, CAUSAL_CONV1D_FWD_BLOCK_M) + max_seqs
        sizes = [
            max_seqs + 1,  # cu_seqlens
            2 * max_chunks,  # chunk_indices
            max_seqs + 1,  # chunk_offsets
            2 * max_conv_blocks,  # conv_block_table
            max_seqs,  # track_mode
            max_seqs,  # track_h_row
            max_seqs,  # track_conv_start
            1,  # num_logical_tokens
            1,  # num_seqs
            max_seqs + 1,  # rule_cu_seqlens
            2 * max_chunks,  # rule_chunk_indices
            max_seqs + 1,  # rule_chunk_offsets
            max_seqs + 1,  # tail_cu_seqlens
            num_tokens,  # tail_token_mask
        ]
        padded = [_table_stride(n) for n in sizes]
        packed = torch.zeros(sum(padded), dtype=torch.int32, device=device)
        views = [
            view[:n] for view, n in zip(torch.split(packed, padded), sizes, strict=True)
        ]
        return cls(
            num_tokens=num_tokens,
            max_seqs=max_seqs,
            max_head_seqs=max_head_seqs,
            max_chunks=max_chunks,
            max_conv_blocks=max_conv_blocks,
            track=track,
            packed=packed,
            cu_seqlens=views[0],
            chunk_indices=views[1].view(max_chunks, 2),
            chunk_offsets=views[2],
            conv_block_table=views[3].view(max_conv_blocks, 2),
            track_mode=views[4],
            track_h_row=views[5],
            track_conv_start=views[6],
            num_logical_tokens=views[7],
            num_seqs=views[8],
            rule_cu_seqlens=views[9],
            rule_chunk_indices=views[10].view(max_chunks, 2),
            rule_chunk_offsets=views[11],
            tail_cu_seqlens=views[12],
            tail_token_mask=views[13],
            host=np.zeros(sum(padded), dtype=np.int32),
            cache_indices=torch.full(
                (max_seqs,), PAD_SLOT_ID, dtype=cache_index_dtype, device=device
            ),
            has_initial_state=torch.zeros(max_seqs, dtype=torch.bool, device=device),
            track_dst=torch.zeros(max_seqs, dtype=torch.int64, device=device),
            rule_cache_indices=rule_cache_indices,
            tail_slots=torch.full(
                (max_seqs,), PAD_SLOT_ID, dtype=cache_index_dtype, device=device
            ),
            head_cu_seqlens=views[9][: max_head_seqs + 1],
            head_cache_indices=rule_cache_indices[:max_head_seqs],
        )

    def runs_recurrent(self) -> bool:
        """Whether this bucket runs all rows token by token: the prefix-cache
        track plan needs the chunked rule's per-chunk states."""
        return not self.track and self.num_tokens <= RECURRENT_MAX_BUCKET_TOKENS

    def can_fit(self, extend_seq_lens: list[int]) -> bool:
        return (
            len(extend_seq_lens) <= self.max_seqs
            and num_rule_seqs(extend_seq_lens, track=self.track) <= self.max_head_seqs
            and sum(extend_seq_lens) <= self.num_tokens
        )

    def fill(
        self,
        *,
        extend_seq_lens: list[int],
        cache_indices: torch.Tensor,
        extend_prefix_lens: torch.Tensor,
        track_rows: Optional[KDAPrefillTrackRows],
    ) -> None:
        """Rebuild the tables for this batch. ``cache_indices`` and
        ``extend_prefix_lens`` are the batch's device tensors."""
        bs = len(extend_seq_lens)
        assert self.can_fit(extend_seq_lens), (
            f"batch of {bs} sequences / {sum(extend_seq_lens)} tokens exceeds the "
            f"captured bounds ({self.max_seqs} / {self.num_tokens})"
        )
        lens = np.asarray(extend_seq_lens, dtype=np.int64)
        # The prefix-cache track plan reads chunk states of every row, so a
        # tracked batch keeps its 1-token rows in the chunked rule.
        num_tail = 0 if track_rows is not None else num_single_token_tail(lens)
        self._write_host_tables(lens=lens, num_tail=num_tail, track_rows=track_rows)
        # A pinned block from the caching host allocator keeps the copy
        # asynchronous and is not reused before the copy completes.
        self.packed.copy_(torch.from_numpy(self.host).pin_memory(), non_blocking=True)
        self.cache_indices[:bs].copy_(cache_indices[:bs])
        self.cache_indices[bs:].fill_(PAD_SLOT_ID)
        head = bs - num_tail
        self.rule_cache_indices[:head].copy_(cache_indices[:head])
        self.rule_cache_indices[head:].fill_(PAD_SLOT_ID)
        self.tail_slots[:num_tail].copy_(cache_indices[head:bs])
        self.tail_slots[num_tail:].fill_(PAD_SLOT_ID)
        torch.gt(extend_prefix_lens[:bs], 0, out=self.has_initial_state[:bs])
        self.has_initial_state[bs:].fill_(False)
        if track_rows is not None:
            self.track_dst[:bs].copy_(track_rows.dst[:bs])

    def _write_host_tables(
        self,
        *,
        lens: np.ndarray,
        num_tail: int,
        track_rows: Optional[KDAPrefillTrackRows],
    ) -> None:
        """Write every host-built table into ``self.host`` in ``packed`` order."""
        bs = lens.shape[0]
        total = int(lens.sum())

        # Padded sequences are empty and sit at the end.
        cu = np.empty(self.max_seqs + 1, dtype=np.int64)
        cu[0] = 0
        np.cumsum(lens, out=cu[1 : bs + 1])
        cu[bs + 1 :] = total
        o = self._write(o=0, values=cu)

        # Sequence-major (seq, chunk) rows: chunk_fwd_o reads the per-chunk states
        # by row, chunk_gated_delta_rule_fwd_h writes them at chunk_offsets[seq] + chunk.
        # Padded rows name the chunk just past sequence 0, which every chunk
        # kernel masks or returns on.
        n_chunks = (lens + GDN_CHUNK_SIZE - 1) // GDN_CHUNK_SIZE
        o = self._write_pairs(
            o=o, counts=n_chunks, rows=self.max_chunks, pad=(0, int(n_chunks[0]))
        )
        offsets = np.empty(self.max_seqs + 1, dtype=np.int64)
        offsets[0] = 0
        np.cumsum(n_chunks, out=offsets[1 : bs + 1])
        offsets[bs + 1 :] = offsets[bs]
        o = self._write(o=o, values=offsets)

        n_blocks = (lens + CAUSAL_CONV1D_FWD_BLOCK_M - 1) // CAUSAL_CONV1D_FWD_BLOCK_M
        o = self._write_pairs(
            o=o, counts=n_blocks, rows=self.max_conv_blocks, pad=(PAD_SLOT_ID, 0)
        )

        track_mode = np.zeros(self.max_seqs, dtype=np.int64)
        track_h_row = np.zeros(self.max_seqs, dtype=np.int64)
        track_conv_start = np.zeros(self.max_seqs, dtype=np.int64)
        if track_rows is not None:
            # Same source rows as the eager plan: h_offsets[row] + chunk.
            for row, chunk in track_rows.chunk_rows:
                track_h_row[row] = offsets[row] + chunk
                track_mode[row] = TRACK_CHUNK_STATE
            for row in track_rows.final_rows:
                track_mode[row] = TRACK_FINAL_STATE
            for row, aligned_len in track_rows.conv_rows:
                track_conv_start[row] = cu[row] + aligned_len - track_rows.conv_len
        o = self._write(o=o, values=track_mode)
        o = self._write(o=o, values=track_h_row)
        o = self._write(o=o, values=track_conv_start)
        o = self._write(o=o, values=np.array([total]))
        o = self._write(o=o, values=np.array([bs]))

        rule_lens = lens.copy()
        rule_lens[bs - num_tail :] = 0
        o = self._write_chunk_tables(o=o, lens=rule_lens)

        head_end = total - num_tail
        tail_cu = np.full(self.max_seqs + 1, total, dtype=np.int64)
        tail_cu[: num_tail + 1] = head_end + np.arange(num_tail + 1)
        o = self._write(o=o, values=tail_cu)
        mask = np.zeros(self.num_tokens, dtype=np.int64)
        mask[head_end:total] = 1
        o = self._write(o=o, values=mask)
        assert o == self.host.shape[0]

    def _write_chunk_tables(self, *, o: int, lens: np.ndarray) -> int:
        """cu_seqlens, (seq, chunk) rows and chunk offsets of the chunked rule."""
        bs = lens.shape[0]
        total = int(lens.sum())
        cu = np.empty(self.max_seqs + 1, dtype=np.int64)
        cu[0] = 0
        np.cumsum(lens, out=cu[1 : bs + 1])
        cu[bs + 1 :] = total
        o = self._write(o=o, values=cu)
        n_chunks = (lens + GDN_CHUNK_SIZE - 1) // GDN_CHUNK_SIZE
        o = self._write_pairs(
            o=o, counts=n_chunks, rows=self.max_chunks, pad=(0, int(n_chunks[0]))
        )
        offsets = np.empty(self.max_seqs + 1, dtype=np.int64)
        offsets[0] = 0
        np.cumsum(n_chunks, out=offsets[1 : bs + 1])
        offsets[bs + 1 :] = offsets[bs]
        return self._write(o=o, values=offsets)

    def _write(self, *, o: int, values: np.ndarray) -> int:
        self.host[o : o + values.shape[0]] = values
        return o + _table_stride(values.shape[0])

    def _write_pairs(
        self, *, o: int, counts: np.ndarray, rows: int, pad: tuple[int, int]
    ) -> int:
        """Write (seq, index) rows, `counts[seq]` indices per sequence, into a
        [rows, 2] table at `o`, padding the tail with `pad`."""
        n = int(counts.sum())
        table = self.host[o : o + 2 * rows].reshape(rows, 2)
        if n:
            table[:n, 0] = np.repeat(np.arange(counts.shape[0]), counts)
            table[:n, 1] = np.arange(n) - np.repeat(np.cumsum(counts) - counts, counts)
        table[n:, 0] = pad[0]
        table[n:, 1] = pad[1]
        return o + _table_stride(2 * rows)


def _table_stride(num_ints: int) -> int:
    """int32 slots a table takes in ``packed``: kernels read some tables with
    vector loads (the SM90 FlashInfer GDN prefill assumes 8-byte cu_seqlens)."""
    return -(-num_ints // _TABLE_ALIGN_INTS) * _TABLE_ALIGN_INTS


def num_rule_seqs(extend_seq_lens: list[int], *, track: bool) -> int:
    """Sequences the chunked rule runs: all of them under the prefix-cache track
    plan, else those before the trailing 1-token rows (see ``fill``)."""
    if track:
        return len(extend_seq_lens)
    lens = np.asarray(extend_seq_lens, dtype=np.int64)
    return lens.shape[0] - num_single_token_tail(lens)


def num_single_token_tail(lens: np.ndarray) -> int:
    """Trailing 1-token sequences: the decode rows of a mixed batch."""
    not_one = np.flatnonzero(lens != 1)
    return int(lens.shape[0] - (not_one[-1] + 1 if not_one.size else 0))
