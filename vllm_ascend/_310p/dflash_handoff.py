# SPDX-License-Identifier: Apache-2.0
"""Fixed-width 310P DFlash handoff operations."""

import torch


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
