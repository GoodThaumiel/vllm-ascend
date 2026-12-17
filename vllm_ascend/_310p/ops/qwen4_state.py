# SPDX-License-Identifier: Apache-2.0
"""Eager MRv1 request ownership for PLE history and compressed QSA keys."""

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
