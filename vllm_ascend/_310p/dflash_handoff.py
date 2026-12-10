# SPDX-License-Identifier: Apache-2.0
"""Fixed-width 310P DFlash handoff operations."""

from collections.abc import Callable

import torch

_FP16_NEG_INF_BITS = -0x0400
_FP16_LOWEST_FINITE_BITS = -0x0401


def _topk_indices_above_neg_inf(
    scores: torch.Tensor, top_k: int, valid: torch.Tensor | None = None
) -> torch.Tensor:
    width = scores.shape[1]
    lanes = torch.arange(width, device=scores.device, dtype=torch.int32)[None, :]
    masked = scores if valid is None else scores.masked_fill(~valid, -65504.0)
    values, ids = masked.topk(top_k, dim=-1)
    bits = values.view(torch.int16)
    # Small 310P TopK uses -65504 for empty lanes. Rank real entries with
    # that score separately, with a positive priority for each original ID.
    above_floor = (bits != _FP16_LOWEST_FINITE_BITS) & (bits != _FP16_NEG_INF_BITS)
    count = above_floor.sum(dim=-1, keepdim=True, dtype=torch.int32)
    floor = scores.view(torch.int16) == _FP16_LOWEST_FINITE_BITS
    if valid is not None:
        floor = floor & valid
    priorities = torch.where(floor, (width - lanes).half(), 0.0)
    floor_scores, floor_ids = priorities.topk(top_k, dim=-1)
    fill_order = (lanes[:, :top_k] - count).clamp_min(0).long()
    fill_ids = torch.where(floor_scores.gather(1, fill_order) > 0, floor_ids.gather(1, fill_order), width)
    return torch.where(above_floor, ids, fill_ids).int()


def screened_local_topk(logits: torch.Tensor, top_k: int, chunk_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Select FP16 candidates from chunks whose maximum can reach the cutoff."""
    rows, vocab = logits.shape
    if chunk_size < 8 or chunk_size & (chunk_size - 1) or vocab % chunk_size:
        raise ValueError("Screened FP16 TopK needs aligned power-of-two chunks")
    num_chunks = vocab // chunk_size
    if not 0 < top_k <= num_chunks or max(num_chunks, top_k * chunk_size) > 2048:
        raise ValueError("Screened FP16 TopK needs at least k chunks and at most 2048 entries per reduced row")
    blocks = logits.view(rows, num_chunks, chunk_size)
    # A single 128-lane ReduceMax on 310P can replace an all-negative-infinity
    # chunk's maximum with -65504. Splitting the reduction preserves its value.
    maxima = blocks.unflatten(-1, (chunk_size // 8, 8)).amax(dim=-1).amax(dim=-1)
    chunks = _topk_indices_above_neg_inf(maxima, top_k)
    # Preserve vocabulary order when the smaller TopK encounters tied scores.
    chunks = chunks.half().topk(top_k, dim=-1, largest=False).values.int()
    row_offsets = torch.arange(rows, device=logits.device, dtype=torch.int32)[:, None] * num_chunks
    packed = blocks.flatten(0, 1).index_select(0, (row_offsets + chunks.clamp_max(num_chunks - 1)).flatten())
    valid_chunks = (chunks != num_chunks).unsqueeze(-1).expand(rows, top_k, chunk_size)
    local_ids = _topk_indices_above_neg_inf(packed.view(rows, -1), top_k, valid_chunks.reshape(rows, -1))
    valid_ids = local_ids < top_k * chunk_size
    local_ids = local_ids.clamp_max(top_k * chunk_size - 1)
    group = local_ids >> (chunk_size.bit_length() - 1)
    lane = local_ids & (chunk_size - 1)
    global_ids = chunks.gather(1, group.long()).long() * chunk_size + lane

    # Only needed when fewer than k scores outrank -inf. The earliest k
    # vocabulary entries then contain enough -inf values to fill the output
    # with the same increasing-ID ties as the large-shape native TopK.
    ranks = torch.arange(top_k, device=logits.device, dtype=torch.int32)[None, :]
    prefix_inf = logits[:, :top_k].view(torch.int16) == _FP16_NEG_INF_BITS
    prefix_priority = torch.where(prefix_inf, (top_k - ranks).half(), 0.0)
    fill_ids = prefix_priority.topk(top_k, dim=-1).indices
    count = valid_ids.sum(dim=1, keepdim=True, dtype=torch.int32)
    fill_order = (ranks - count).clamp_min(0)
    ids = torch.where(valid_ids, global_ids, fill_ids.gather(1, fill_order.long()))
    return logits.gather(1, ids), ids


def greedy_selector_tokens(candidate_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
    """Walk the DFlash2 score table with the same ties and anchor as the Triton path."""
    _, steps, _ = candidate_ids.shape
    edges = scores.argmax(dim=-1)
    parent = edges[:, 0, :1]
    tokens = [candidate_ids[:, 0].gather(1, parent)]
    for step in range(1, steps):
        parent = edges[:, step].gather(1, parent)
        tokens.append(candidate_ids[:, step].gather(1, parent))
    return torch.cat(tokens, dim=1)


def score_selector_edges(
    predecessors: torch.Tensor,
    successors: torch.Tensor,
    candidates: torch.Tensor,
    unary: torch.Tensor,
    hidden: torch.Tensor,
    anchors: torch.Tensor,
) -> torch.Tensor:
    """Evaluate the selector's predecessor/successor bilinear scores."""
    batch, steps, top_k = candidates.shape
    rank = hidden.shape[-1]
    previous = torch.cat((anchors.reshape(batch, 1, 1).expand(-1, 1, top_k), candidates[:, :-1]), dim=1)
    prev_code = predecessors.index_select(0, previous.flatten().to(torch.int32)).reshape(-1, top_k, rank)
    next_code = successors.index_select(0, candidates.flatten().to(torch.int32)).reshape(-1, top_k, rank)
    weighted = prev_code * hidden.reshape(-1, 1, rank)
    return unary.unsqueeze(-2) + torch.bmm(weighted, next_code.transpose(1, 2)).reshape(batch, steps, top_k, top_k)


def grouped_draft_conv(
    hidden: torch.Tensor,
    delta: torch.Tensor,
    base: torch.Tensor,
    width: int,
) -> torch.Tensor:
    """Apply causal convolution within each request block."""
    _, taps, groups = delta.shape
    blocks = hidden.reshape(-1, width, groups, hidden.shape[-1] // groups)
    coeff = delta.reshape(-1, width, taps, groups, 1) + base.reshape(1, 1, taps, groups, -1)
    out = coeff[:, :, 0] * blocks
    for tap in range(1, min(width, taps)):
        shifted = torch.cat((torch.zeros_like(blocks[:, :tap]), blocks[:, :-tap]), dim=1)
        out = out + coeff[:, :, tap] * shifted
    return out.reshape_as(hidden)


def normalize_draft_block_table(
    raw_table: torch.Tensor, counts: torch.Tensor, columns: torch.Tensor, null_pages: int
) -> torch.Tensor:
    """Exclude stale tail entries and collapse the physical null page range."""
    allocated = columns[None, :] < counts[:, None]
    normalized = torch.where((raw_table >= 0) & (raw_table < null_pages), 0, raw_table)
    return torch.where(allocated, normalized, -1)


def compact_draft_pages(
    lengths: torch.Tensor,
    tables: torch.Tensor,
    columns: torch.Tensor,
    width: int,
    page_size: int,
    window: int | None,
    first_page: int,
    page_count: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack visible pages and guard the attention read range on device."""
    if window is None:
        start = torch.zeros_like(lengths)
    else:
        start = torch.div((lengths - width - window + 1).clamp_min(0), page_size, rounding_mode="floor")
    stop = torch.div(lengths + page_size - 1, page_size, rounding_mode="floor")
    page = start[:, None] + columns
    live = page < stop[:, None]
    packed = tables.gather(1, page.clamp_max(tables.shape[1] - 1).long())
    invalid = (lengths < width) | (stop > tables.shape[1])
    invalid = invalid | (live & ((packed < first_page) | (packed >= page_count))).any(dim=1)
    return lengths - start * page_size, torch.where(live, packed, 0), invalid


def accepted_draft_anchor(sampled: torch.Tensor, vocab_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Get the last emitted token and rejected-lane count from padded output."""
    valid = (sampled >= 0) & (sampled < vocab_size)
    counts = valid.sum(dim=1, dtype=torch.int32)
    last = sampled.gather(1, (counts - 1).clamp_min(0).long()[:, None]).squeeze(1)
    return torch.where((counts > 0) & (last < vocab_size), last, -1).to(torch.int32), sampled.shape[1] - counts


def uniform_greedy_verify(
    target_ids: torch.Tensor, draft_ids: torch.Tensor, lanes: torch.Tensor
) -> torch.Tensor:
    """Emit matching drafts and the first correction, or the bonus on full acceptance."""
    mismatches = target_ids[:, :-1] != draft_ids
    first = torch.where(mismatches, lanes[:-1], lanes.numel() - 1).amin(dim=1)
    return torch.where(lanes[None, :] <= first[:, None], target_ids, -1)


def uniform_greedy_from_logits(
    logits: torch.Tensor, draft_ids: torch.Tensor, lanes: torch.Tensor
) -> torch.Tensor:
    """Reduce packed verification and bonus rows together before greedy acceptance."""
    width = lanes.numel()
    target_ids = logits.argmax(dim=-1).to(torch.int32).reshape(-1, width)
    return uniform_greedy_verify(target_ids, draft_ids.reshape(-1, width - 1), lanes)


def vocab_parallel_greedy_ids(
    local_logits: torch.Tensor,
    vocab_start: int,
    padding: int,
    gather_pairs: Callable[[torch.Tensor], torch.Tensor],
) -> torch.Tensor:
    """Reduce one score and token ID per row and rank in vocabulary order."""
    if padding:
        local_logits[:, -padding:].fill_(-float("inf"))
    # On 310P max(dim) can return an out-of-range index on an all -inf row.
    # The original full-vocabulary sampler uses argmax.
    index = local_logits.argmax(dim=-1, keepdim=True)
    score = local_logits.gather(dim=-1, index=index).float()
    pair = torch.cat((score, (index + vocab_start).float()), dim=-1)
    gathered = gather_pairs(pair).view(local_logits.shape[0], -1, 2)
    winner = gathered[:, :, 0].argmax(dim=-1, keepdim=True)
    return gathered[:, :, 1].gather(dim=-1, index=winner).squeeze(-1).to(torch.int32)
