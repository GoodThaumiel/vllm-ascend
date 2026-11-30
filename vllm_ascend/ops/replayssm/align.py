# SPDX-License-Identifier: Apache-2.0
"""Publication of exact, block-aligned checkpoints for ReplaySSM SD."""

import torch
from vllm.model_executor.layers.mamba.mamba_utils import get_temporal_copy_spec

from vllm_ascend.ops.replayssm.ascendc import replayssm_sd_compact
from vllm_ascend.ops.replayssm.cache import REPLAYSSM_SD_MAX_HISTORY


def replay_checkpoint_copy_spec(state, block_ids, block_index, _accepted):
    # A GDN checkpoint is always in the first block. Native MTP offsets
    # the source by the accepted candidate index, which lives in our ring.
    return get_temporal_copy_spec(state, block_ids, block_index, 1)


def accepted_at_boundary(start: int, accepted: int, block_size: int) -> int:
    """Number of newly accepted input tokens to the next cache boundary."""
    distance = block_size - start % block_size
    return distance if distance <= accepted else 0


def history_at_boundary(
    positions: torch.Tensor,
    bases: torch.Tensor,
    flush: torch.Tensor,
    accepted: torch.Tensor,
    ring_len: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Resolve where the accepted prefix lives after the current verify."""
    folded = flush != 0
    lengths = torch.where(folded, 0, positions) + accepted
    starts = torch.where(folded, (bases + positions) % ring_len, bases)
    return lengths, starts


def publish_checkpoints(
    layers,
    copies: list[tuple[int, int, int]],
    checkpoint_slots: torch.Tensor,
    ring_slots: torch.Tensor,
    lengths: torch.Tensor,
    bases: torch.Tensor,
    ring_len: int,
    logical_limit: int,
    *,
    conv_dim_first: bool,
) -> None:
    """Publish conv and temporal state at the accepted boundary."""
    flush = torch.ones_like(lengths)
    remaining = lengths
    chunk_bases = bases
    # The existing compact op consumes up to 16 entries per call. Split only
    # wide-window histories; the ring itself is read-only during publication.
    chunks = []
    for offset in range(0, logical_limit, REPLAYSSM_SD_MAX_HISTORY):
        chunks.append((remaining.clamp(0, REPLAYSSM_SD_MAX_HISTORY), chunk_bases))
        remaining = lengths - offset - REPLAYSSM_SD_MAX_HISTORY
        chunk_bases = (chunk_bases + REPLAYSSM_SD_MAX_HISTORY) % ring_len

    for layer in layers:
        conv, checkpoint = layer.kv_cache[:2]
        if conv_dim_first:
            conv = conv.transpose(-1, -2)
        for source, dest, accepted in copies:
            bias = accepted - 1
            if source != dest:
                checkpoint[dest].copy_(checkpoint[source])
            if bias or source != dest:
                source_conv = conv[source, bias:]
                if source == dest:
                    source_conv = source_conv.clone()
                conv[dest, : source_conv.shape[0]].copy_(source_conv)
        # The verify status buffer is idle after model forward. Compact v1
        # writes one status per (row, value head, V tile).
        tasks = len(copies) * checkpoint.shape[1] * (checkpoint.shape[2] // 32)
        for history, chunk_base in chunks:
            replayssm_sd_compact(
                checkpoint,
                layer._replayssm_sd_d_ring,
                layer._replayssm_sd_k_ring,
                layer._replayssm_sd_g_ring,
                checkpoint_slots,
                history,
                chunk_base,
                flush,
                layer._replayssm_sd_verify_status[:tasks],
                ring_slots=ring_slots,
            )
