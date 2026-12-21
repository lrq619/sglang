"""Per-step prefill token budget of mixed chunked prefill."""

from __future__ import annotations

from typing import Optional

import msgspec


class MixedPrefillBudget(msgspec.Struct, frozen=True):
    # Token budget handed to the prefill adder; decode rows of a mixed step
    # count against it.
    chunked_prefill_size: Optional[int]
    # Decode rows reserved out of chunked_prefill_size.
    mixed_decode_tokens: int
    # Whether this step may run the prefill together with the decode rows.
    mixes: bool


def resolve_mixed_prefill_budget(
    *,
    is_mixed_chunk: bool,
    chunked_prefill_size: Optional[int],
    running_bs: int,
    mixed_prefill_tokens: Optional[int],
) -> MixedPrefillBudget:
    """``mixed_prefill_tokens`` (a runtime override): None keeps the default
    budget of chunked_prefill_size - running_bs prefill tokens; p >= 1 fixes
    the prefill tokens of a mixed step at p, capped so the step stays within
    chunked_prefill_size; p <= 0 turns mixing off, so a prefill step runs alone
    and pauses the decode rows."""
    if not is_mixed_chunk or (
        mixed_prefill_tokens is not None and mixed_prefill_tokens <= 0
    ):
        return MixedPrefillBudget(
            chunked_prefill_size=chunked_prefill_size,
            mixed_decode_tokens=0,
            mixes=False,
        )
    if mixed_prefill_tokens is None or running_bs == 0:
        # With no decode rows the step is a plain prefill of the whole chunk.
        return MixedPrefillBudget(
            chunked_prefill_size=chunked_prefill_size,
            mixed_decode_tokens=running_bs,
            mixes=True,
        )
    return MixedPrefillBudget(
        chunked_prefill_size=min(
            running_bs + mixed_prefill_tokens, chunked_prefill_size
        ),
        mixed_decode_tokens=running_bs,
        mixes=True,
    )
