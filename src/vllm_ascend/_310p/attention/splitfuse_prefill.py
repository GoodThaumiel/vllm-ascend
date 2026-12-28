# SPDX-License-Identifier: Apache-2.0
"""Logical query segments for 310P3 compressed SplitFuse prefill."""

from typing import NamedTuple

import torch

QUERY_CHUNK = 64
MAX_SEGMENTS = 192
# A 4200-token target can use six 768-token manager blocks, each with 12 kernel pages.
MAX_TABLE_COLUMNS = 72
UNDERFILLED_MIXED_TOKENS = (2442, 3210)
VERIFY_REQUESTS = 63
VERIFY_WIDTH = 6
VERIFY_TOKENS = VERIFY_REQUESTS * VERIFY_WIDTH
TWO_CALL_PREFILLS = ((528, 3072), (1536, 1536))
TWO_CALL_MIXED_TOKENS = tuple(VERIFY_TOKENS + prefill for prefill, _ in TWO_CALL_PREFILLS)


class SplitFuseSchedule(NamedTuple):
    query_lens: torch.Tensor
    context_lens: torch.Tensor
    block_table: torch.Tensor


def _matches_mixed_batch(attn_metadata, query_lens, block_table, prefill_prefix_pairs) -> bool:
    contexts = attn_metadata.seq_lens_list
    if (
        attn_metadata.num_prefills != 1
        or query_lens.shape != (64,)
        or query_lens.dtype != torch.int32
        or query_lens.device.type != "cpu"
        or block_table.shape != (64, MAX_TABLE_COLUMNS)
        or contexts is None
        or len(contexts) != 64
    ):
        return False
    lengths = query_lens.tolist()
    prefill = lengths[-1]
    if prefill != attn_metadata.num_actual_tokens - VERIFY_TOKENS or lengths[:-1] != [VERIFY_WIDTH] * VERIFY_REQUESTS:
        return False
    prefix = contexts[-1] - prefill
    if (prefill, prefix) not in prefill_prefix_pairs:
        return False
    return all(3606 <= context <= 4185 for context in contexts[:-1])


def is_underfilled_mixed_batch(attn_metadata, query_lens, block_table) -> bool:
    """Cover the measured 63 six-position verify rows and one aligned prefill."""
    return _matches_mixed_batch(attn_metadata, query_lens, block_table, ((2064, 768), (2064, 1536), (2832, 768)))


def get_two_call_schedule(forward_context, attn_metadata, query_lens, context_lens, block_table):
    """Keep the measured verify-first layouts in their original request order."""
    schedules = getattr(forward_context, "splitfuse_two_call_schedules", None)
    key = id(attn_metadata)
    if schedules is not None and key in schedules:
        return schedules[key]
    if (
        context_lens.shape != query_lens.shape
        or context_lens.dtype != torch.int32
        or block_table.dtype != torch.int32
        or block_table.device != context_lens.device
        or not context_lens.is_contiguous()
        or not block_table.is_contiguous()
        or not query_lens.is_contiguous()
        or not _matches_mixed_batch(attn_metadata, query_lens, block_table, TWO_CALL_PREFILLS)
    ):
        return None
    schedule = (
        SplitFuseSchedule(query_lens[:VERIFY_REQUESTS], context_lens[:VERIFY_REQUESTS], block_table[:VERIFY_REQUESTS]),
        SplitFuseSchedule(query_lens[VERIFY_REQUESTS:], context_lens[VERIFY_REQUESTS:], block_table[VERIFY_REQUESTS:]),
    )
    if schedules is None:
        schedules = {}
        forward_context.splitfuse_two_call_schedules = schedules
    schedules[key] = schedule
    return schedule


def prefill_schedule_groups(forward_context, draft_layers=()) -> list[dict[str, int]]:
    """Describe actual target dispatch from shapes only for the optional stage trace."""
    metadata = forward_context.attn_metadata
    if not isinstance(metadata, dict):
        return []
    groups = {}
    schedules = getattr(forward_context, "splitfuse_prefill_schedules", {})
    two_call_layers = getattr(forward_context, "splitfuse_two_call_layers", {})
    for name, layer in metadata.items():
        table = getattr(layer, "block_tables", None)
        if name in draft_layers or table is None or table.ndim != 2 or not getattr(layer, "num_prefills", 0):
            continue
        key = id(layer)
        if key not in groups:
            schedule = schedules.get(key)
            groups[key] = {
                "layers": 0,
                "columns": table.shape[1],
                "segments": schedule.query_lens.numel() if schedule is not None else 0,
            }
            if key in two_call_layers:
                groups[key]["two_call_layers"] = two_call_layers[key]
        groups[key]["layers"] += 1
    return list(groups.values())


def make_query_schedule(
    query_lengths: list[int], context_lens: torch.Tensor, block_table: torch.Tensor, chunk: int
) -> SplitFuseSchedule:
    parents, lengths, tails = [], [], []
    for request, queries in enumerate(query_lengths):
        for begin in range(0, queries, chunk):
            end = min(queries, begin + chunk)
            parents.append(request)
            lengths.append(end - begin)
            # Subtract the deferred query tail from the original device KV length.
            # Right-aligned causal attention then uses the original absolute positions.
            tails.append(queries - end)
    device = context_lens.device
    indices = torch.tensor(parents, dtype=torch.int64).to(device, non_blocking=True)
    tail = torch.tensor(tails, dtype=context_lens.dtype).to(device, non_blocking=True)
    return SplitFuseSchedule(
        torch.tensor(lengths, dtype=torch.int32),
        context_lens.index_select(0, indices) - tail,
        block_table.index_select(0, indices),
    )


def get_prefill_schedule(forward_context, attn_metadata, query_lens, context_lens, block_table):
    # Reuse the schedule across layers sharing this metadata during one forward.
    # The per-forward cache is separate from the tables used by the KV writer.
    schedules = getattr(forward_context, "splitfuse_prefill_schedules", None)
    metadata_id = id(attn_metadata)
    if schedules is not None and metadata_id in schedules:
        return schedules[metadata_id]
    if (
        query_lens.device.type != "cpu"
        or query_lens.ndim != 1
        or query_lens.dtype != torch.int32
        or context_lens.shape != query_lens.shape
        or context_lens.dtype != torch.int32
        or block_table.ndim != 2
        or block_table.shape[0] < query_lens.numel()
        or not 1 <= block_table.shape[1] <= MAX_TABLE_COLUMNS
        or block_table.dtype != torch.int32
        or block_table.device != context_lens.device
    ):
        return None

    lengths = query_lens.tolist()
    if any(length <= 0 for length in lengths) or sum(lengths) != attn_metadata.num_actual_tokens:
        return None
    # The verified long-query shapes have page-aligned cached prefixes.
    # The host copy gates eligibility and device lengths drive the schedule.
    context_lengths = attn_metadata.seq_lens_list
    if context_lengths is None or len(context_lengths) != len(lengths):
        return None
    if any(
        context < length or (length > QUERY_CHUNK and (context - length) % QUERY_CHUNK)
        for length, context in zip(lengths, context_lengths, strict=True)
    ):
        return None
    segments = sum((length + QUERY_CHUNK - 1) // QUERY_CHUNK for length in lengths)
    if segments == len(lengths) or segments > MAX_SEGMENTS:
        return None
    cached = make_query_schedule(lengths, context_lens, block_table, QUERY_CHUNK)
    if schedules is None:
        schedules = {}
        forward_context.splitfuse_prefill_schedules = schedules
    schedules[metadata_id] = cached
    return cached
