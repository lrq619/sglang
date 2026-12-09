"""Request migration accounting for /commit_all (agent_serving experiments, not upstream).

/commit_all on instance A persists every live request's KV to L3, evicts the
requests and returns one *entry* per rid (``migration_entry``): the tokens it had
generated and its stats on A. The caller resubmits the request (prompt + those
tokens) to an instance B with ``resume`` = the entries of every earlier leg,
oldest first, each with the caller's ``requeue_s`` added (commit_all returned to
resubmit sent, measured on the caller's clock).

B's final meta_info is then rewritten by ``merge_resumed_meta_info`` so a
migrated request reads like one that never moved: request_received_ts,
prompt_tokens, cached_tokens(_details), queue_time and the prefill stamps come
from the leg that ran the first prefill, completion_tokens counts every leg.
What moving cost goes to meta_info["migration"]:

    latency = commit_s + requeue_s + queue_s + reprefill_s + interrupted_prefill_s

interrupted_prefill_s is the prefill a leg had started when it was evicted
(forward entry to eviction), lost to the move like the commit itself.

commit_s and the stamps of a leg are measured on that leg's instance, requeue_s
on the caller's: no difference is taken across machines.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional

from sglang.srt.observability.req_time_stats import convert_time_to_realtime
from sglang.srt.utils.msgspec_utils import msgspec_to_builtins

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import Req

# finish_reason["message"] of a request /commit_all evicted (err_type "migrated").
MIGRATED_ABORT_MESSAGE = "migrated by /commit_all"

# meta_info keys B computed over its own leg only; recomputed or dropped on merge.
_LEG_LOCAL_KEYS = (
    "first_token_latency",
    "decode_throughput",
    "before_queue",
    "after_prefill",
    "other_queue",
    "prefill_latency",
    "storage_prefetch_wait",
    "storage_staging_wait",
    "api_server_dispatch_finish_ts",
    "response_sent_to_client_ts",
)


def migration_entry(
    *,
    output_ids: List[int],
    request_stats: Dict[str, Any],
    request_received_ts: Optional[float],
    queue_time: float,
    commit_s: float,
    flush_s: float,
    evicted_ts: float,
    kv_tokens: int,
) -> Dict[str, Any]:
    """One rid of a /commit_all reply. ``request_stats`` is the request's
    RequestOutputStats as builtins; ``queue_time`` includes a wait still open;
    ``kv_tokens`` is the KV the request had computed (kv_committed_len), the
    most the next leg can find in the cache."""
    time_stats = request_stats.get("time_stats") or {}
    return {
        "output_ids": list(output_ids),
        "request_received_ts": request_received_ts,
        "prompt_tokens": request_stats["prompt_tokens"],
        "cached_tokens": request_stats["cached_tokens"],
        "cached_tokens_details": request_stats.get("cached_tokens_details"),
        "queue_time": queue_time,
        "forward_entry_time": time_stats.get("forward_entry_time"),
        "prefill_finished_time": time_stats.get("prefill_finished_time"),
        "storage_prefetch_wait": time_stats.get("storage_prefetch_wait"),
        "commit_s": commit_s,
        "flush_s": flush_s,
        "evicted_ts": evicted_ts,
        "kv_tokens": kv_tokens,
    }


def commit_all_entries(
    *,
    running: List[Req],
    chunked: Optional[Req],
    waiting: List[Req],
    build_request_stats: Callable[[Req], Any],
    commit_started: float,
    flush_s: float,
) -> Dict[str, Dict[str, Any]]:
    """rid -> entry for every live request, taken before the eviction resets them.
    commit_s runs from the scheduler receiving /commit_all (it first waits for the
    in-flight batch) to here, after the L3 flush; flush_s is the flush alone."""
    now = time.perf_counter()
    reqs = list(running)
    if chunked is not None and not chunked.finished() and chunked not in reqs:
        reqs.append(chunked)
    queued = [r for r in waiting if r not in reqs]
    entries = {}
    for req in reqs + queued:
        stats = req.time_stats
        queue_time = stats.queue_duration_s
        if req in queued and stats.wait_queue_entry_time > 0.0:
            queue_time += now - stats.wait_queue_entry_time
        entries[req.rid] = migration_entry(
            output_ids=req.output_ids,
            request_stats=msgspec_to_builtins(build_request_stats(req)),
            request_received_ts=(
                convert_time_to_realtime(stats.created_time)
                if stats.created_time > 0.0
                else None
            ),
            queue_time=queue_time,
            commit_s=now - commit_started,
            flush_s=flush_s,
            evicted_ts=convert_time_to_realtime(now),
            kv_tokens=req.kv.kv_committed_len,
        )
    return entries


def _interrupted_prefill_s(leg: Dict[str, Any]) -> float:
    start, evicted = leg.get("forward_entry_time"), leg.get("evicted_ts")
    if start is None or evicted is None or leg.get("prefill_finished_time") is not None:
        return 0.0
    return max(0.0, evicted - start)


def _prefill_s(leg: Dict[str, Any]) -> float:
    start, end = leg.get("forward_entry_time"), leg.get("prefill_finished_time")
    if start is None or end is None or end < start:
        return 0.0
    return end - start


def merge_resumed_meta_info(
    meta_info: Dict[str, Any], resume: List[Dict[str, Any]]
) -> Dict[str, Any]:
    """Rewrite the finished meta_info of the last leg of a migrated request."""
    current = {
        "output_ids": [None] * int(meta_info.get("completion_tokens") or 0),
        "prompt_tokens": meta_info.get("prompt_tokens"),
        "cached_tokens": meta_info.get("cached_tokens"),
        "cached_tokens_details": meta_info.get("cached_tokens_details"),
        "queue_time": meta_info.get("queue_time") or 0.0,
        "forward_entry_time": meta_info.get("forward_entry_time"),
        "prefill_finished_time": meta_info.get("prefill_finished_time"),
        "storage_prefetch_wait": meta_info.get("storage_prefetch_wait"),
    }
    legs = list(resume) + [current]
    # The first leg that prefilled is the request's normal path; legs evicted
    # while still queued only add queueing to it.
    first = next(
        (i for i, leg in enumerate(legs) if leg.get("prefill_finished_time") is not None),
        len(legs) - 1,
    )
    normal, later = legs[first], legs[first + 1 :]

    out = {k: v for k, v in meta_info.items() if k not in _LEG_LOCAL_KEYS}
    out["prompt_tokens"] = legs[0]["prompt_tokens"]
    out["completion_tokens"] = sum(len(leg["output_ids"]) for leg in legs)
    out["cached_tokens"] = normal["cached_tokens"]
    out["cached_tokens_details"] = normal["cached_tokens_details"]
    out["queue_time"] = sum(leg["queue_time"] or 0.0 for leg in legs[: first + 1])
    for key in ("forward_entry_time", "prefill_finished_time", "storage_prefetch_wait"):
        if normal.get(key) is None:
            out.pop(key, None)
        else:
            out[key] = normal[key]
    received = legs[0].get("request_received_ts")
    if received is not None:
        out["request_received_ts"] = received
        if out.get("request_finished_ts") is not None:
            out["e2e_latency"] = out["request_finished_ts"] - received

    commit_s = sum(leg.get("commit_s") or 0.0 for leg in resume)
    requeue_s = sum(leg.get("requeue_s") or 0.0 for leg in resume)
    queue_s = sum(leg["queue_time"] or 0.0 for leg in later)
    reprefill_s = sum(_prefill_s(leg) for leg in later)
    interrupted_s = sum(_interrupted_prefill_s(leg) for leg in resume)
    out["migration"] = {
        "num": len(resume),
        "latency": commit_s + requeue_s + queue_s + reprefill_s + interrupted_s,
        "flush_s": sum(leg.get("flush_s") or 0.0 for leg in resume),
        "commit_s": commit_s,
        "requeue_s": requeue_s,
        "queue_s": queue_s,
        "reprefill_s": reprefill_s,
        "interrupted_prefill_s": interrupted_s,
        "reprefill_tokens": sum(
            (leg["prompt_tokens"] or 0) - (leg["cached_tokens"] or 0) for leg in later
        ),
        "resumed_prompt_tokens": sum(leg["prompt_tokens"] or 0 for leg in later),
        "resumed_cached_tokens": sum(leg["cached_tokens"] or 0 for leg in later),
        "resumed_cached_tokens_details": [
            leg.get("cached_tokens_details") for leg in later
        ],
        "tokens_before_last_move": sum(len(leg["output_ids"]) for leg in resume),
        # B's own leg before the merge, for per-leg accounting by the caller.
        "last_leg": {
            **{k: v for k, v in current.items() if k != "output_ids"},
            "completion_tokens": len(current["output_ids"]),
            "request_received_ts": meta_info.get("request_received_ts"),
            "request_finished_ts": meta_info.get("request_finished_ts"),
        },
    }
    return out
