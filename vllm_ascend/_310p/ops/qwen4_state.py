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


@dataclass(frozen=True)
class Step:
    rows: tuple[Row, ...]
    ids: torch.Tensor
    offsets: torch.Tensor
    history: torch.Tensor
    dummy: bool = False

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
        self.owners: dict[str, tuple[int, int]] = {}

    def release(self, ids):
        for req_id in ids:
            old = self.owners.pop(req_id, None)
            if old is not None:
                self.free.append(old[0])

    def prepare(self, batch, lengths):
        rows = []
        offsets = [0]
        history = torch.full((len(lengths), 2), self.eos, device="cpu", dtype=torch.long)
        for i, count in enumerate(lengths):
            req_id = batch.req_ids[i]
            past = int(batch.num_computed_tokens_cpu[i])
            if req_id not in self.owners:
                if past != 0 or not self.free:
                    raise RuntimeError("Qwen4 cannot restore missing PLE/QSA history")
                self.owners[req_id] = (self.free.pop(), 0)
            slot, expected = self.owners[req_id]
            if past != expected or count <= 0:
                raise RuntimeError(f"Qwen4 discontinuous request state, expected {expected}, got {past}")
            ids = batch.token_ids_cpu_tensor[i]
            if past:
                n = min(past, 2)
                history[i, -n:] = ids[past - n : past]
            start = offsets[-1]
            end = start + int(count)
            rows.append(Row(start, end, past, slot))
            offsets.append(end)
            self.owners[req_id] = (slot, past + int(count))
        ids = torch.cat(
            [batch.token_ids_cpu_tensor[i, row.past : row.past + row.end - row.start] for i, row in enumerate(rows)]
        ).long()
        return Step(tuple(rows), ids, torch.tensor(offsets, device="cpu"), history)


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

    def stage(self, step, n):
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

    def prepare(self, step, n, model, input_ids):
        self.stage(step, n)
        if not self.embeddings:
            for layer in model.language_model.model.layers:
                ple = getattr(layer, "ple", None)
                if ple is not None:
                    embed = ple.ple_embedding
                    self.embeddings[embed] = torch.empty(
                        self.capacity, embed.embedding_dim, device=input_ids.device, dtype=torch.half
                    )
        for embed, buffer in self.embeddings.items():
            target = buffer[:n]
            if step.dummy:
                target.zero_()
            else:
                local = embed.lookup_cpu(step)
                target[: len(step.rows)].copy_(local)
                if n > len(step.rows):
                    target[len(step.rows) :].zero_()
