# SPDX-License-Identifier: Apache-2.0
"""Scope the 310P MRv1 compatibility change to DFlash draft model construction."""

from contextvars import ContextVar
from math import gcd

import torch

DFLASH_MRV1_LOADING: ContextVar[bool] = ContextVar("dflash_mrv1_loading", default=False)
DFLASH_MAX_DRAFT_TOKENS = 7
# prepare_ copies a full 32-byte block per int32 field even for smaller K.
DFLASH_QUERY_DMA_LANES = 8


def dflash_align_block_multiple(target_bytes_per_token: int, draft_bytes_per_token: int) -> int:
    """Use complete 128-token kernel pages in both views of the shared KV backing."""
    return 128 * draft_bytes_per_token // gcd(target_bytes_per_token, draft_bytes_per_token)


def dflash_prefix_align_enabled(spec, cache) -> bool:
    return (
        spec is not None
        and spec.method == "dflash"
        and cache is not None
        and cache.enable_prefix_caching
        and cache.mamba_cache_mode == "align"
    )


def pad_dflash_prefix_pages(config) -> None:
    """Finalize manager block sizes before scheduler and worker specs are built."""
    cache = config.cache_config
    target = config.model_config
    draft = config.speculative_config.draft_model_config
    parallel = config.parallel_config
    target_bytes = 4 * target.get_num_kv_heads(parallel) * target.get_head_size()
    draft_bytes = 4 * draft.get_num_kv_heads(parallel) * draft.get_head_size()
    multiple = dflash_align_block_multiple(target_bytes, draft_bytes)
    size = (cache.block_size + multiple - 1) // multiple * multiple
    if cache.prefix_match_unit is not None:
        raise ValueError("310P DFlash prefix caching requires automatic hash sizing for aligned KV groups")
    cache.block_size = cache.mamba_block_size = size
    cache.mamba_page_size_padded = size * target_bytes


def dflash_layer_attention(config, layer_index, upstream, layer_causal):
    layers = getattr(config, "layer_types", None) or ()
    sliding_count = layers.count("sliding_attention")
    if not DFLASH_MRV1_LOADING.get() or not 0 < sliding_count < len(layers):
        return upstream(config, layer_index)
    if layers[layer_index] != "sliding_attention":
        return None, layer_causal(config, layer_index)
    options = getattr(config, "dflash_config", None) or {}
    window = options.get("swa_window_size", getattr(config, "sliding_window", None))
    if window is None or window <= 0:
        raise ValueError("310P DFlash sliding layers require a positive window")
    return window, layer_causal(config, layer_index)


def usable_decode_sizes(capture_sizes, max_requests: int, max_tokens: int, width: int) -> frozenset[int]:
    """Select exact, unpadded DFlash decode shapes from the configured sizes."""
    limit = min(max_requests * width, max_tokens)
    return frozenset(size for size in capture_sizes or () if 0 < size <= limit and size % width == 0)


def pack_query_lanes(field, width: int):
    """Pack the live lanes of each row from the prepare operator's DMA layout."""
    return field[:, :width].reshape(-1)


def uniform_draft_handoff_fits(
    rows: int, actual_tokens: int, draft_lengths: list[int], width: int, capacity: int
) -> bool:
    """Only hand off complete fixed-width rows that fit the staging buffers."""
    return (
        rows > 0
        and actual_tokens == rows * width
        and actual_tokens <= capacity
        and len(draft_lengths) == rows
        and all(draft == width - 1 for draft in draft_lengths)
    )


def retained_page_range(length: int, width: int, page_size: int, window: int | None) -> tuple[int, int]:
    """Keep every page visible to any query token in the draft block."""
    if length < width:
        raise ValueError("310P DFlash context is shorter than its query window")
    earliest_token = 0 if window is None else max(length - width - window + 1, 0)
    return earliest_token // page_size, (length + page_size - 1) // page_size


def validate_packed_context(offsets: list[int], rows: int, tokens: int) -> None:
    if (
        len(offsets) != rows + 1
        or offsets[0] != 0
        or offsets[-1] != tokens
        or any(left >= right for left, right in zip(offsets, offsets[1:]))
    ):
        raise ValueError(f"310P DFlash invalid packed context bounds: rows={rows}, tokens={tokens}")


def draft_context_slots(positions, rows, live, table, *, page_size, page_count, null_pages):
    """Map already evaluated tokens, ignoring rejected lanes and retired pages."""
    columns = positions // page_size
    in_table = (columns >= 0) & (columns < table.shape[1])
    pages = table[rows, columns.masked_fill(~in_table, 0)]
    if torch.any(live & (~in_table | (pages < 0) | (pages >= page_count))):
        raise RuntimeError("310P DFlash accepted context points outside its allocated KV pages")
    slots = pages * page_size + positions % page_size
    return slots.masked_fill(~live | (pages < null_pages), -1).to(torch.int32)
