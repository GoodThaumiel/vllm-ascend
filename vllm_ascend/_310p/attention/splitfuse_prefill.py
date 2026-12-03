# SPDX-License-Identifier: Apache-2.0
"""Logical query segments for 310P3 compressed SplitFuse prefill."""

from typing import NamedTuple

import torch

QUERY_CHUNK = 64
MAX_SEGMENTS = 192


class SplitFuseSchedule(NamedTuple):
    query_lens: torch.Tensor
    context_lens: torch.Tensor
    block_table: torch.Tensor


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
        or not 1 <= block_table.shape[1] <= 64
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
