# SPDX-License-Identifier: Apache-2.0
"""Qwen4 text QSA. Positions count tokens, group indices count completed quartets."""

from dataclasses import dataclass

import torch

GROUP = 4
TOP = 512
FIRST_SPARSE = (TOP + 1) * GROUP


def rotate(x, cache):
    """NeoX partial RoPE. Text uses a single position for all three MRoPE axes."""
    cos, sin = cache[:, None].chunk(2, -1)
    left, right, rest = x.split((32, 32, x.size(-1) - 64), -1)
    return torch.cat((left * cos - right * sin, right * cos + left * sin, rest), -1)


def _decode_rope(x, cache):
    """Keep each FP16 multiply rounded before the final add/subtract."""
    if (
        x.device.type == "npu"
        and x.dtype == cache.dtype == torch.float16
        and x.is_contiguous()
        and cache.is_contiguous()
        and x.storage_offset() % 16 == cache.storage_offset() % 16 == 0
        and hasattr(torch.ops.qwen4_310p, "index_rope")
    ):
        return torch.ops.qwen4_310p.index_rope(x.flatten(1), cache).view_as(x)
    return rotate(x, cache)


def compress(row, k, tail):
    """Pool complete groups and save up to three raw keys for the next chunk."""
    offset = row.past % GROUP
    if offset:
        k = torch.cat((tail[:offset], k))
    full = k.size(0) // GROUP
    extra = k.size(0) - full * GROUP
    if extra:
        tail[:extra].copy_(k[-extra:])
    if not full:
        return None
    return k[: full * GROUP].reshape(full, GROUP, 128).float().mean(1).to(k.dtype)


def select_blocks(q, keys, first_position):
    # All rows passed here see >= 513 complete blocks. Projected heads are
    # replicated across TP ranks. Only materialize scores for this chunk.
    scores = (q.flatten(0, 1) @ keys.t()).view(q.size(0), 4, -1).float().relu().sum(1)
    visible = (
        torch.arange(first_position + 1, first_position + q.size(0) + 1, device=q.device, dtype=torch.int32) // GROUP
    )
    groups = torch.arange(keys.size(0), device=q.device, dtype=torch.int32)
    scores.masked_fill_(groups[None, :] >= visible[:, None], -float("inf"))
    # A positive scaling by sqrt(128) does not change the selected set.
    return scores.topk(TOP, dim=-1, sorted=False).indices


@dataclass(frozen=True)
class MixedSelection:
    """One packed decode prefix followed by the usual per-request chunks."""

    count: int
    decode: tuple[torch.Tensor, torch.Tensor] | None
    chunks: list[torch.Tensor | None]


def additive_mask(rows, selected, width, device):
    """Produce an additive mask over *logical* KV columns, before the page lookup."""
    if isinstance(selected, MixedSelection):
        n = selected.count
        if selected.decode is None:
            lengths = torch.tensor([r.past + 1 for r in rows[:n]], device="cpu", dtype=torch.int32).to(device)
            prefix = (
                torch.arange(width, device=device, dtype=torch.int32)[None, :] >= lengths[:, None]
            ).half() * -10000.0
        else:
            prefix = decode_mask(selected.decode, width)
        return torch.cat((prefix, additive_mask(rows[n:], selected.chunks, width, device)))
    if isinstance(selected, tuple):
        return decode_mask(selected, width)
    columns = torch.arange(width, device=device, dtype=torch.int32)
    parts = []
    for row, indices in zip(rows, selected, strict=True):
        length = row.end - row.start
        pos = torch.arange(row.past, row.past + length, dtype=torch.int32, device=device)
        allowed = columns[None, :] <= pos[:, None]
        if indices is not None:
            n = indices.size(0)
            blocks = torch.zeros(n, width // GROUP, dtype=torch.float16, device=device)
            blocks.scatter_(1, indices, 1.0)
            open_group = (pos[-n:] + 1) // GROUP
            keep = (blocks > 0) | (columns[::GROUP][None, :] >= open_group[:, None] * GROUP)
            allowed[-n:] &= keep.unsqueeze(2).expand(-1, -1, GROUP).reshape(n, width)
        parts.append(allowed)
    return (~torch.cat(parts)).half() * -10000.0


def _score(q, block_keys):
    return torch.bmm(q, block_keys.transpose(1, 2)).float().relu().sum(1)


def _rank(scores):
    # The measured 310P3 sort path matches TopK order, including ties, for
    # this B64 decode range. Do not change prefill or smaller batches.
    if scores.device.type == "npu" and scores.size(0) == 64 and TOP < scores.size(1) <= 1050:
        return scores.sort(descending=True).indices[:, :TOP].contiguous()
    return scores.topk(TOP, dim=-1, sorted=False).indices


def decode_index(qk, rows, keys, tail, cache, q_norm, k_norm):
    """Batch all one-token updates, including reordered slots and unequal context lengths."""

    # Each (slot, group) is unique in a scheduler step. Never read another
    # request's raw tail, and only publish a key on the fourth token.
    def ids(items):
        return torch.tensor(items, dtype=torch.long, device="cpu").to(qk.device, non_blocking=True)

    n = len(rows)
    q, k = qk[:n].split((512, 128), -1)
    partial = [i for i, r in enumerate(rows) if r.past % GROUP != GROUP - 1]
    complete = [i for i, r in enumerate(rows) if r.past % GROUP == GROUP - 1]
    if partial:
        where = ids([rows[i].slot * 3 + rows[i].past % GROUP for i in partial])
        value = k.contiguous() if len(partial) == n else k.index_select(0, ids(partial))
        tail.view(-1, 128).index_copy_(0, where, value)
    start = rows[0].slot
    contiguous = all(r.slot == start + i for i, r in enumerate(rows))
    slots = None if contiguous else ids([r.slot for r in rows])

    def lookup(data):
        return data[start : start + n] if contiguous else data.index_select(0, slots)

    if complete:
        if len(complete) == n:
            buffer = lookup(tail)
            last = k
        else:
            buffer = tail.index_select(0, ids([rows[i].slot for i in complete]))
            last = k.index_select(0, ids(complete))
        pooled = torch.cat((buffer, last[:, None]), 1).float().mean(1).to(k.dtype)
        positions = ids([rows[i].past - 3 for i in complete])
        rotated = _decode_rope(k_norm(pooled)[:, None], cache.index_select(0, positions))
        targets = ids([rows[i].slot * keys.size(1) + rows[i].past // GROUP for i in complete])
        keys.view(-1, 128).index_copy_(0, targets, rotated.squeeze(1))
    count = (max(r.past for r in rows) + 1) // GROUP
    if count <= TOP:
        return None
    positions = ids([r.past for r in rows])
    rotary = cache.index_select(0, positions)
    q = _decode_rope(q_norm(q.reshape(-1, 128)).view(n, 4, 128), rotary)
    block_keys = lookup(keys)[:, :count]
    scores = _score(q, block_keys)
    lengths = positions.int() + 1
    if any((r.past + 1) // GROUP != count for r in rows):
        groups = torch.arange(count, device=q.device, dtype=torch.int32)
        scores.masked_fill_(groups[None, :] >= (lengths // GROUP)[:, None], -float("inf"))
    return rows, (_rank(scores), lengths)


def decode_mask(selected, width):
    indices, lengths = selected
    # A shorter row can have fewer than 512 groups, so clip all unconditionally
    # selected padding with the true per-row length. Include the partial quartet.
    blocks = torch.zeros(len(lengths), width // GROUP, dtype=torch.float16, device=indices.device)
    blocks.scatter_(1, indices, 1.0)
    columns = torch.arange(width, dtype=torch.int32, device=indices.device)
    complete = (lengths // GROUP) * GROUP
    allowed = (blocks > 0).unsqueeze(2).expand(-1, -1, GROUP).reshape(len(lengths), width)
    valid = (allowed | (columns[None, :] >= complete[:, None])) & (columns[None, :] < lengths[:, None])
    return (~valid).half() * -10000.0


def decode_metadata(selected, table, graph=None, *, mixed_lengths=False):
    """Aligned logical quartets and page rows for direct and compact attention."""
    indices, lengths = selected
    n = indices.size(0)
    # Append the length in the last column of each 32-byte aligned row.
    extra = 8 - table.size(1) % 8
    metadata = torch.cat((table, lengths[:, None].expand(-1, extra)), 1)
    ids = indices.int().contiguous()
    if graph is not None:
        # At most 512 complete quartets need no ranking. Preserve their
        # original order, even when a shorter request reuses the graph.
        ids = torch.where(graph.short[:n], graph.prefix[:n], ids)
    elif mixed_lengths:
        # A short request's TopK includes masked slots in arbitrary order.
        # Direct attention consumes an ordered dense prefix for such lanes.
        prefix = torch.arange(TOP, device=ids.device, dtype=torch.int32)[None, :]
        dense = torch.where(prefix * GROUP < lengths[:, None], prefix, 0)
        ids = torch.where(lengths[:, None] < FIRST_SPARSE, dense, ids)
    return ids, metadata


def pack_decode(selected, table, key, value, *, fused=True, graph=None):
    """Decode with 512 complete groups and 0–3 tail tokens per request."""
    import torch_npu

    indices, lengths = selected
    n = indices.size(0)
    if fused and table.size(1) < 256:
        ids, metadata = decode_metadata(selected, table, graph)
    else:
        metadata = None
        tail = torch.where(lengths % 4 == 0, 0, lengths // 4)
        groups = torch.cat((indices.int(), tail[:, None].expand(-1, 16)), 1)
        ids = table.gather(1, (groups // 16).long()) * 16 + groups % 16
    pages = n * 33

    def allocate():
        return torch_npu.empty_with_format(size=(pages, 16, 64, 16), dtype=key.dtype, device=key.device, acl_format=29)

    compact_k, compact_v = allocate(), allocate()
    torch.ops.qwen4_310p.pack_pages(key, value, ids.view(-1, 16), compact_k, compact_v, metadata)
    if graph is not None:
        return compact_k, compact_v, graph.pages[:n], graph.compact_lengths[:n]
    return (
        compact_k,
        compact_v,
        torch.arange(pages, dtype=torch.int32, device=key.device).view(n, 33),
        2048 + lengths % 4,
    )


def graph_scores(q, keys, key_slots):
    # Hold the FP16 rounding point before the original FP32 head reduction.
    if (
        q.device.type == "npu"
        and q.size(0) in (32, 64)
        and q.dtype == keys.dtype == torch.float16
        and keys.shape[1:] == (1050, 128)
        and keys.size(0) <= 1024
        and q.is_contiguous()
        and hasattr(torch.ops.qwen4_310p, "index_dot")
    ):
        return torch.ops.qwen4_310p.index_dot(q.flatten(1), keys, key_slots).float().relu().sum(1)
    return _score(q, keys.index_select(0, key_slots))


def window_index(qk, graph, keys, tail, cache, q_norm, k_norm, *, rollback=None, raw=None):
    """Overwrite rejected quartets before scoring. Mask future keys per query."""
    n, w = qk.size(0), graph.width
    b = n // w
    slots = graph.slots[:b]
    q, k = qk.split((512, 128), -1)
    order = graph.order[: b * (3 + w)]
    if raw is not None:
        source = raw.view(-1, 128)
        source.index_copy_(0, graph.raw_ids[:n], k.contiguous())
    else:
        source = torch.cat(
            (tail.index_select(0, slots), rollback.index_select(0, slots), k.reshape(b, w, 128)), 1
        ).view(-1, 128)
    saved = source.index_select(0, order).view(b, 3 + w, 128)
    if raw is None:
        rollback.index_copy_(0, slots, saved)
    groups = graph.groups
    pooled = saved[:, : groups * 4].reshape(-1, 4, 128).float().mean(1).half()
    rotated = _decode_rope(k_norm(pooled)[:, None], cache.index_select(0, graph.starts[: b * groups]))
    keys.view(-1, 128).index_copy_(0, graph.key_ids[: b * groups], rotated.squeeze(1))
    q = _decode_rope(q_norm(q.reshape(-1, 128)).view(n, 4, 128), cache.index_select(0, graph.positions[:n]))
    visible = keys.index_select(0, graph.key_slots[:b])
    scores = torch.bmm(q.reshape(b, w * 4, 128), visible.transpose(1, 2)).view(n, 4, -1).float().relu().sum(1)
    scores.masked_fill_(graph.invalid[:n], -float("inf"))
    return _rank(scores)


def graph_index(qk, inputs, keys, tail, cache, q_norm, k_norm):
    """Fixed work per lane. The request order and quartet phase change on every replay."""
    n = qk.size(0)
    slots, positions, starts, tail_ids, key_ids, key_slots = inputs.lanes(n).unbind()
    q, k = qk.split((512, 128), -1)
    previous = tail.index_select(0, slots)
    pooled = torch.cat((previous, k[:, None]), 1).float().mean(1).half()
    tail.view(-1, 128).index_copy_(0, tail_ids, k.contiguous())
    rotated = _decode_rope(k_norm(pooled)[:, None], cache.index_select(0, starts))
    keys.view(-1, 128).index_copy_(0, key_ids, rotated.squeeze(1))
    q = _decode_rope(q_norm(q.reshape(-1, 128)).view(n, 4, 128), cache.index_select(0, positions))
    scores = graph_scores(q, keys, key_slots)
    scores.masked_fill_(inputs.invalid[:n], -float("inf"))
    return _rank(scores)


def graph_mask(indices, invalid, width, offsets):
    # Invalid groups include the open quartet, which must stay visible up to
    # context_lens. With <= TOP complete groups all valid ones are selected.
    n = indices.size(0)
    # Scalar scatter_ dispatches AI_CPU ScatterElements on small batches.
    # Use aligned 32-byte rows for the same AI Core ScatterUpdate as QSA keys.
    blocks = invalid.half().view(-1, 1).expand(-1, 16).contiguous()
    targets = (indices + offsets).flatten()
    updates = torch.ones(n * TOP, 16, dtype=torch.float16, device=indices.device)
    blocks.index_copy_(0, targets, updates)
    mask = (blocks[:, 0].reshape(n, -1) - 1.0) * 10000.0
    return torch.nn.functional.pad(
        mask.unsqueeze(2).expand(-1, -1, GROUP).reshape(n, -1), (0, width - mask.size(1) * GROUP)
    )


def sparse_layout(rows, selected):
    """For each query, point to its top-512 row or -1 for causal attention."""
    n = rows[-1].end
    layout = torch.zeros(((n + 15) // 16 * 16, 2), device="cpu", dtype=torch.int32)
    layout[:, 1] = -1
    parts = []
    count = 0
    if isinstance(selected, MixedSelection):
        count = selected.count
        layout[:count, 0] = torch.tensor([r.past + 1 for r in rows[:count]], dtype=torch.int32, device="cpu")
        if selected.decode is not None:
            layout[:count, 1] = torch.arange(count, dtype=torch.int32, device="cpu")
            parts.append(selected.decode[0])
        rows, selected = rows[count:], selected.chunks
    start = count if parts else 0
    for row, groups in zip(rows, selected, strict=True):
        length = row.end - row.start
        layout[row.start : row.end, 0] = torch.arange(
            row.past + 1, row.past + length + 1, dtype=torch.int32, device="cpu"
        )
        if groups is not None:
            m = groups.size(0)
            layout[row.end - m : row.end, 1] = torch.arange(start, start + m, dtype=torch.int32, device="cpu")
            start += m
            parts.append(groups)
    return layout, parts


def sparse_nz(rows, selected, width, device):
    """Fuse causality, block selection, tail and the final NZ transpose."""
    if (
        isinstance(selected, tuple)
        or not 2048 <= rows[-1].end <= 8192
        or width > 8192
        or width % 16
        or not hasattr(torch.ops.qwen4_310p, "sparse_mask")
    ):
        return None
    layout, parts = sparse_layout(rows, selected)
    if not parts:
        return None
    import torch_npu

    ids = parts[0] if len(parts) == 1 else torch.cat(parts)
    out = torch_npu.empty_with_format(
        size=(1, width // 16, len(layout), 16), dtype=torch.float16, device=device, acl_format=29
    )
    torch.ops.qwen4_310p.sparse_mask(ids.int().contiguous(), layout.to(device), out)
    return out
