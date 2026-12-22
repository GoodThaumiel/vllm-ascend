# SPDX-License-Identifier: Apache-2.0
"""MRv1 request ownership for PLE history and compressed QSA keys."""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Row:
    start: int
    end: int
    past: int
    slot: int
    ple_slot: int | None = None
    completed: tuple[tuple[int, int], ...] = ()  # (exclusive sequence end, physical full-attention block)
    drafts: int = 0
    previous_start: int | None = None
    history_offset: int = 0


@dataclass(frozen=True)
class Step:
    rows: tuple[Row, ...]
    ids: torch.Tensor
    offsets: torch.Tensor
    history: torch.Tensor
    dummy: bool = False
    prefix: "PrefixPages | None" = None

    @classmethod
    def profile(cls, tokens, eos):
        return cls(
            (Row(0, tokens, 0, 0),),
            torch.zeros(tokens, dtype=torch.long, device="cpu"),
            torch.tensor([0, tokens], device="cpu"),
            torch.full((1, 2), eos, device="cpu"),
            True,
        )


class RequestSlots:
    """Keep a slot until completion or preemption, including unscheduled steps."""

    def __init__(self, capacity, eos):
        self.eos = eos
        self.free = list(reversed(range(capacity)))
        self.candidates = {}
        self.owners: dict[str, tuple[int, int]] = {}

    def release(self, ids):
        for req_id in ids:
            self.candidates.pop(req_id, None)
            old = self.owners.pop(req_id, None)
            if old is not None:
                self.free.append(old[0])

    def prepare(self, batch, lengths, prefix=None, requests=None, scheduled_drafts=None):
        rows = []
        offsets = [0]
        history = torch.full((len(lengths), 2), self.eos, device="cpu", dtype=torch.long)
        for i, count in enumerate(lengths):
            req_id = batch.req_ids[i]
            past = int(batch.num_computed_tokens_cpu[i])
            fresh = req_id not in self.owners
            if fresh:
                if (past != 0 and prefix is None) or not self.free:
                    raise RuntimeError("Qwen4 cannot restore missing QSA history")
                self.owners[req_id] = (self.free.pop(), past)
            slot, expected = self.owners[req_id]
            drafts = len((scheduled_drafts or {}).get(req_id, ()))
            previous = self.candidates.pop(req_id, None)
            if drafts > 7 or (drafts and count != drafts + 1):
                raise RuntimeError("Qwen4 verify requires one anchor plus up to seven draft tokens")
            if not ((past == expected if previous is None else previous < past <= expected) and count > 0):
                raise RuntimeError(f"Qwen4 discontinuous request state, expected {expected}, got {past}")
            ids = batch.token_ids_cpu_tensor[i]
            if past:
                n = min(past, 2)
                history[i, -n:] = ids[past - n : past]
            start = offsets[-1]
            end = start + int(count)
            completed = ()
            ple_slot = None
            if prefix is not None:
                tables = requests[req_id].block_ids
                ple_slot = tables[prefix.ple_group][(past + int(count) - 1) // prefix.size]
                if not 0 < ple_slot < len(prefix.ends):
                    raise RuntimeError("Invalid Qwen4 PLE Mamba slot")
                completed = prefix.prepare(tables[prefix.group], slot, past, int(count), fresh)
            if drafts:
                self.candidates[req_id] = past
            rows.append(Row(start, end, past, slot, ple_slot, () if drafts else completed, drafts, previous))
            offsets.append(end)
            self.owners[req_id] = (slot, past + int(count))
        if prefix is not None and len({r.ple_slot for r in rows}) != len(rows):
            raise RuntimeError("Qwen4 requests cannot share a writable PLE slot")
        ids = torch.cat(
            [batch.token_ids_cpu_tensor[i, row.past : row.past + row.end - row.start] for i, row in enumerate(rows)]
        ).long()
        return Step(tuple(rows), ids, torch.tensor(offsets, device="cpu"), history, prefix=prefix)


def ngram_ids(step, eos, multipliers, sizes, offsets):
    """CPU int64 arithmetic beside the TP-sharded host table, without [B,T] padding."""
    ids = step.ids
    prev = ids.roll(1)
    prev2 = ids.roll(2)
    starts = step.offsets[:-1]
    prev[starts] = step.history[:, 1]
    prev2[starts] = step.history[:, 0]
    has_second = step.offsets[1:] - starts > 1
    prev2[starts[has_second] + 1] = step.history[has_second, 1]
    prev2.masked_fill_(prev == eos, eos)
    pair = (ids * multipliers[0]) ^ (prev * multipliers[1])
    triple = pair ^ (prev2 * multipliers[2])
    return torch.cat([pair[:, None] % sizes[:8], triple[:, None] % sizes[8:]], dim=1) + offsets


class DecodeInputs:
    """Stable addresses shared by all captured decode sizes on one MRv1 stream."""

    def __init__(self, capacity, limit, device):
        self.capacity = capacity
        self.limit = limit
        self.tokens = capacity
        self.ple_slots = torch.empty(capacity, device=device, dtype=torch.long)
        self.indices = torch.empty(6, capacity, device=device, dtype=torch.long)
        self.invalid = torch.empty(capacity, limit // 4, device=device, dtype=torch.bool)
        self.mask_offsets = (torch.arange(capacity, device="cpu") * (limit // 4)).view(-1, 1).to(device)
        self.embeddings = {}
        self.lengths = torch.empty(capacity, device=device, dtype=torch.int32)
        self.compact_lengths = torch.empty_like(self.lengths)
        self.short = torch.empty(capacity, 1, device=device, dtype=torch.bool)
        self.prefix = torch.empty(capacity, 512, device=device, dtype=torch.int32)
        self.pages = torch.arange(capacity * 33, device="cpu", dtype=torch.int32).view(capacity, 33).to(device)
        self.ones = torch.ones(capacity, device="cpu", dtype=torch.int32)

    def lanes(self, n):
        return self.indices.view(-1)[: n * 6].view(6, n)

    def stage(self, step, n, ple_blocks=None):
        if not 0 < n <= self.capacity:
            raise ValueError("Qwen4 graph size exceeds request capacity")
        rows = () if step.dummy else step.rows
        if len(rows) > n or any(r.start != i or r.end != i + 1 for i, r in enumerate(rows)):
            raise ValueError("Qwen4 FULL capture requires one token per request")
        if len({r.slot for r in rows}) != len(rows) or any(
            not 0 <= r.slot < self.capacity or not 0 <= r.past < self.limit for r in rows
        ):
            raise ValueError("Invalid Qwen4 graph slot or position")
        # Scratch slots are disjoint from all live slots, including unscheduled
        # requests. Invalid writes (e.g. a key for a partial quartet) go there too.
        stride = self.limit // 4
        lanes = []
        for i in range(n):
            scratch = self.capacity + i
            slot, pos = (rows[i].slot, rows[i].past) if i < len(rows) else (scratch, 0)
            first = pos - pos % 4
            tail = slot * 3 + pos % 4 if pos % 4 != 3 else scratch * 3
            key = slot * stride + pos // 4 if pos % 4 == 3 else self.capacity * stride + i
            lanes.append((slot, pos, first, tail, key, min(slot, self.capacity)))
        data = torch.tensor(lanes, device="cpu", dtype=torch.long).t().contiguous()
        self.lanes(n).copy_(data)
        if ple_blocks is not None:
            # No graph padding write can touch a cache block, even when it is
            # unreferenced by the current batch but still eligible for a hit.
            slots = [r.ple_slot for r in rows] + [ple_blocks + i for i in range(len(rows), n)]
            self.ple_slots[:n].copy_(torch.tensor(slots, device="cpu", dtype=torch.long))
        groups = torch.arange(stride, device="cpu")
        lengths = data[1].int() + 1
        self.invalid[:n].copy_(groups[None, :] >= (lengths // 4)[:, None])
        # Before the first sparse token, pack the original order including
        # the partial quartet. Do not dereference unallocated logical pages.
        self.lengths[:n].copy_(lengths)
        self.compact_lengths[:n].copy_(torch.minimum(lengths, 2048 + lengths % 4))
        self.short[:n].copy_(lengths[:, None] < 2052)
        prefix = torch.arange(512, device="cpu", dtype=torch.int32)[None, :]
        self.prefix[:n].copy_(torch.where(prefix * 4 < lengths[:, None], prefix, 0))

    def prepare(self, step, n, model, input_ids, ple_blocks=None):
        self.stage(step, n, ple_blocks)
        if not self.embeddings:
            for layer in model.language_model.model.layers:
                ple = getattr(layer, "ple", None)
                if ple is not None:
                    embed = ple.ple_embedding
                    self.embeddings[embed] = torch.empty(
                        self.tokens, embed.embedding_dim, device=input_ids.device, dtype=torch.half
                    )
        for embed, buffer in self.embeddings.items():
            target = buffer[:n]
            if step.dummy:
                target.zero_()
            else:
                local = embed.lookup_cpu(step)
                target[: len(local)].copy_(local)
                if n > len(local):
                    target[len(local) :].zero_()


class WindowInputs(DecodeInputs):
    """Static decode buffers. Only real B x W batches use this descriptor."""

    def __init__(self, capacity, limit, device, width, *, draft=False):
        self.capacity, self.limit, self.width = capacity, limit, width
        self.draft = draft
        self.tokens = n = capacity * width
        self.groups = g = (width + 3) // 4
        self.embeddings = {}

        def ids(count):
            return torch.empty(count, device=device, dtype=torch.long)

        self.slots = ids(capacity)
        self.key_slots = ids(capacity)
        self.order = ids(capacity * (3 + width))
        self.positions = ids(n)
        self.key_ids = ids(capacity * g)
        self.starts = ids(capacity * g)
        self.lengths = torch.empty(capacity, device=device, dtype=torch.int32)
        self.query_lens = torch.full((capacity,), width, device="cpu", dtype=torch.int32)
        self.layout = torch.empty(((n + 15) // 16 * 16, 2), device=device, dtype=torch.int32)
        self.invalid = torch.empty(n, limit // 4, device=device, dtype=torch.bool)
        if draft:
            self.raw_ids = ids(n)
        else:
            self.history = ids(capacity * 9)
            self.ple_slots = ids(capacity)
            start = torch.arange(capacity, device="cpu")[:, None, None] * (9 + width)
            offsets = torch.arange(width, device="cpu")[:, None] + torch.arange(10, device="cpu")
            self.windows = (start + offsets).flatten().to(device)

    def stage(self, step, n, ple_blocks=None):
        w, stride = self.width, self.limit // 4
        b = n // w
        rows = () if step.dummy else step.rows
        if not 0 < b <= self.capacity or n != b * w or (not step.dummy and len(rows) != b):
            raise ValueError("Expected exact Qwen4 speculative descriptor")
        if len({r.slot for r in rows}) != len(rows) or any(
            r.start != i * w
            or r.end != r.start + w
            or not 0 <= r.slot < self.capacity
            or not 0 <= r.past <= self.limit - w
            for i, r in enumerate(rows)
        ):
            raise ValueError("Invalid Qwen4 speculative row")
        slots, positions, order, starts, key_ids, ple, history, raw = [], [], [], [], [], [], [], []
        for i in range(b):
            r = rows[i] if rows else Row(i * w, (i + 1) * w, 0, self.capacity + i)
            slots.append(r.slot)
            positions.extend(range(r.past, r.past + w))
            off = r.past % 4
            if self.draft:
                base = r.slot * self.limit + r.past
                raw.extend(range(base, base + w))
                order.extend(range(base - off, base + w))
            else:
                if ple_blocks is None or not 0 <= r.history_offset < w or (rows and not 0 <= r.ple_slot < ple_blocks):
                    raise ValueError("Invalid Qwen4 PLE window")
                ple.append(r.ple_slot if rows else ple_blocks + i)
                base = ple[-1] * (8 + w) + r.history_offset
                history.extend(range(base, base + 9))
                # Source per lane = eager tail, previous rollback, new raw keys.
                base = i * (6 + 2 * w)
                start = 0
                if r.previous_start is not None:
                    if not 1 <= r.past - r.previous_start <= w:
                        raise ValueError("Invalid Qwen4 accepted window")
                    start = 3 + (r.past // 4 - r.previous_start // 4) * 4
                order.extend(range(base + start, base + start + off))
                order.extend(range(base + 6 + w, base + 6 + 2 * w))
            order.extend([0] * (3 - off))
            for j in range(self.groups):
                valid = bool(rows) and j < (off + w) // 4
                group = r.past // 4 + j
                starts.append(4 * group if valid else 0)
                key_ids.append(r.slot * stride + group if valid else self.capacity * stride + i * self.groups + j)

        def put(dst, values):
            dst[: len(values)].copy_(torch.as_tensor(values, device="cpu", dtype=dst.dtype))

        put(self.slots, slots)
        put(self.key_slots, [min(s, self.capacity) for s in slots])
        put(self.order, order)
        put(self.positions, positions)
        put(self.key_ids, key_ids)
        put(self.starts, starts)
        if self.draft:
            put(self.raw_ids, raw)
        else:
            put(self.history, history)
            put(self.ple_slots, ple)
        length = torch.tensor(positions, device="cpu", dtype=torch.int32) + 1
        put(self.lengths, length[w - 1 :: w].contiguous())
        put(self.invalid, torch.arange(stride, device="cpu")[None, :] >= (length // 4)[:, None])
        layout = torch.zeros(((n + 15) // 16 * 16, 2), dtype=torch.int32, device="cpu")
        layout[:, 1] = -1
        layout[:n, 0] = length
        layout[:n, 1] = torch.where(length >= 2052, torch.arange(n, device="cpu"), -1)
        put(self.layout, layout)


class PrefixPages:
    """Mirror complete full-attention pages, never the relocatable Mamba slots.

    Only the scheduler selects hits. Each full block owns its QSA quartets
    while PLE uses a separate short-conv Mamba group. No token hashes
    or separate eviction policy are needed. Copies use the model stream.
    """

    def __init__(self, layers, group, ple_group, size, blocks, padding):
        if size < 9 or size % 4:
            raise ValueError("Qwen4 prefix pages must hold the PLE window and complete QSA quartets")
        self.ple_group = ple_group
        self.group = group
        self.size = size
        self.groups = size // 4
        self.ends = [0] * blocks
        self.hits = 0
        indexers = [getattr(getattr(layer, "self_attn", None), "indexer", None) for layer in layers]
        indexers = [idx for idx in indexers if idx is not None and idx.sparse_enabled]
        self.page_bytes = sum(self.groups * idx.keys.size(-1) * idx.keys.element_size() for idx in indexers)
        if self.page_bytes > padding:
            raise ValueError(
                f"Qwen4 prefix needs {self.page_bytes} bytes per block, GDN padding provides {padding}. "
                "For 35B-A3B TP2 MTP use --block-size 768 or automatic sizing."
            )
        self.keys = [(idx, idx.keys.new_empty((blocks, self.groups, idx.keys.size(-1)))) for idx in indexers]

    def prepare(self, ids, slot, past, count, fresh):
        end = past + count
        if end // self.size == past // self.size and past % self.size and not fresh:
            return ()
        if fresh and past % self.size:
            raise RuntimeError(f"Qwen4 unaligned prefix hit: {past}")
        last = (end - 1) // self.size
        if last >= len(ids) or any(not 0 < b < len(self.ends) for b in ids[: last + 1]):
            raise RuntimeError("Qwen4 invalid full attention page table")
        if fresh and past:
            pages = ids[: past // self.size]
            if any(self.ends[b] != (i + 1) * self.size for i, b in enumerate(pages)):
                raise RuntimeError("Qwen4 prefix hit has missing QSA pages")
            for idx, snapshots in self.keys:
                for i, b in enumerate(pages):
                    idx.keys[slot, i * self.groups : (i + 1) * self.groups].copy_(snapshots[b])
                idx.tail[slot].zero_()
            self.hits += 1
        # Invalidate reused block IDs before the first write, including
        # partially filled pages. A shared hit is never in the write range.
        for i in range((past + self.size - 1) // self.size, last + 1):
            self.ends[ids[i]] = 0
        return tuple(((i + 1) * self.size, ids[i]) for i in range(past // self.size, end // self.size))

    def publish(self, step):
        # Runs after eager forward or ACLGraph replay, including a decode
        # step that just completed a page. Ignore all padded graph lanes.
        for row in step.rows:
            for end, block in row.completed:
                for idx, snapshots in self.keys:
                    snapshots[block].copy_(idx.keys[row.slot, end // 4 - self.groups : end // 4])
                self.ends[block] = end


def stage_quartet(row, keys, tail, saved):
    """Restore the incomplete accepted quartet before replacing the speculative suffix."""
    offset = row.past % 4
    if row.previous_start is not None and offset:
        start = row.past - offset - (row.previous_start // 4) * 4
        tail[:offset].copy_(saved[start : start + offset])
    if row.drafts:
        if offset:
            saved[:offset].copy_(tail[:offset])
        saved[offset : offset + len(keys)].copy_(keys)
