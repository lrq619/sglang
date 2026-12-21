"""Gated delta rule over a varlen batch of short rows, state pool in place.

The chunked (WY) form on tensor cores for multi-token rows and a recurrent
step for one-token rows, in one launch; see
jit/csrc/attention/gdn_chunk_varlen.cuh. Same inputs as the triton
fused_recurrent_gated_delta_rule_packed_varlen, which it replaces for
captured mixed-prefill buckets.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args

if TYPE_CHECKING:
    from tvm_ffi.module import Module


@cache_once
def _jit_gdn_chunk_varlen_module(
    chunk: int, a_log_dtype: torch.dtype, dt_bias_dtype: torch.dtype
) -> Module:
    args = make_cpp_args(chunk, a_log_dtype, dt_bias_dtype)
    return load_jit(
        "gdn_chunk_varlen",
        *args,
        cuda_files=["attention/gdn_chunk_varlen.cuh"],
        cuda_wrappers=[("run", f"GdnChunkVarlenKernel<{args}>::run")],
    )


# Grid depth: a CTA per (value slice, v head) runs every row of its group.
# Measured on B300: 2 beats 4 and 8 for one prefill row over 1 to 4 decode rows.
_NUM_GROUPS = 2


def chunk_size_for(num_tokens: int) -> int:
    """Tokens per chunk for a bucket of ``num_tokens``: the smallest supported
    tile that holds any row of the bucket, so a row runs as a single chunk."""
    return 16 if num_tokens <= 16 else 32 if num_tokens <= 32 else 64


def is_supported(
    *,
    state_dtype: torch.dtype,
    num_q_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
) -> bool:
    return (
        state_dtype == torch.float32
        and head_k_dim == 128
        and head_v_dim == 128
        and num_v_heads % num_q_heads == 0
    )


def gdn_chunk_varlen(
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    scale: float,
    state_pool: torch.Tensor,
    state_indices: torch.Tensor,
    cu_seqlens: torch.Tensor,
    num_seqs: torch.Tensor,
    num_q_heads: int,
    output: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Runs rows ``0 .. num_seqs[0]`` of ``cu_seqlens`` with the states of
    ``state_indices`` and returns ``[1, T, HV, V]``; tokens past the last row
    come out zero. The launch grid depends on ``state_indices.shape[0]`` and
    the token count only, so it is safe to capture."""
    T = mixed_qkv.shape[0]
    HV, V = state_pool.shape[1], state_pool.shape[2]
    o = mixed_qkv.new_empty((1, T, HV, V)) if output is None else output
    _jit_gdn_chunk_varlen_module(chunk_size_for(T), A_log.dtype, dt_bias.dtype).run(
        mixed_qkv,
        a,
        b,
        A_log,
        dt_bias,
        o.view(T, HV, V),
        state_pool,
        state_indices,
        cu_seqlens,
        num_seqs,
        float(scale),
        int(num_q_heads),
        min(_NUM_GROUPS, state_indices.shape[0]),
    )
    return o
