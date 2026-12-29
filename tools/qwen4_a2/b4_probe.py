# SPDX-License-Identifier: Apache-2.0
"""Distributed preflight for all three B4 shard geometries. All reference tensors stay on CPU."""

import torch
import torch.distributed as dist
from b4_contract import TILE, geometry, library


def prepared(n, padded, device):
    rows = (torch.arange(n, dtype=torch.int64) * 19 + 3) % 64
    base = torch.arange(64, dtype=torch.int32) * 128
    last = torch.arange(64, dtype=torch.int64) + 4100
    draft = torch.arange(192, dtype=torch.int64).reshape(64, 3) + 5100
    tokens = torch.cat((last[:, None], draft), 1)[rows]
    pos = base[rows, None] + torch.arange(4, dtype=torch.int64)
    ids = torch.zeros(padded, 4, dtype=torch.int32)
    positions = torch.zeros(padded, 4, dtype=torch.int64)
    ids[:n] = tokens
    positions[:n] = pos
    lengths = torch.zeros(64, dtype=torch.int32)
    lengths[:n] = base[rows] + 4
    expected = (
        ids.reshape(-1),
        positions.reshape(-1),
        lengths,
        torch.arange(padded * 4) >= n * 4,
        rows.repeat_interleave(4),
        torch.arange(4, dtype=torch.int32).repeat(n),
        torch.arange(n * 4, dtype=torch.int64),
        torch.tensor([4 * (j if j <= padded else n) for j in range(66)], dtype=torch.int32),
    )
    outputs = [torch.empty_like(t, device=device) for t in expected]
    torch.ops.q4_b4_step.prepare(*(t.to(device) for t in (rows, base, last, draft)), *outputs, padded)
    for ref, result in zip(expected, outputs):
        torch.testing.assert_close(result.cpu(), ref, rtol=0, atol=0)


def sample_case(rank, tp, n, dtype):
    cols, tiles = geometry(tp)
    x = torch.full((4 * n, cols), -7.0, dtype=dtype)
    ids = torch.zeros((n, 4), dtype=torch.int32)
    out = torch.zeros((n, 4), dtype=torch.int64)
    count = torch.arange(n, dtype=torch.int32) % 4 + 1
    # Exercise the first and final element of a shard, tile boundaries,
    # ties within one tile and across tiles/ranks. Every rank can be the winner.
    for r in range(n):
        for k in range(4):
            i = r * 4 + k
            owner = (r + k) % tp
            offset = (cols - 1, 0, TILE - 1, TILE, TILE + 13, cols - 16)[(r + k * 3) % 6]
            token = owner * cols + offset
            if rank == owner:
                x[i, offset] = 3
            if i % 7 == 1:
                if rank == 0:
                    x[i, 2] = x[i, 3] = x[i, TILE + 1] = 5
                if rank == tp - 1:
                    x[i, cols - 1] = 5
                token = 2
            if k < int(count[r]):
                out[r, k] = token
            if k < 3:
                ids[r, k + 1] = token if k + 1 < int(count[r]) else (token + 1) % (cols * tp)
    return x, ids, out, count, tiles


def validate(rank, tp):
    torch.ops.load_library(str(library()))
    device = f"npu:{rank}"
    for n, padded in ((1, 1), (5, 5), (13, 14), (21, 24), (49, 56), (63, 64), (64, 64)):
        prepared(n, padded, device)
    for n, dtype in ((1, torch.float32), (5, torch.bfloat16), (16, torch.float32), (64, torch.bfloat16)):
        x, ids, want, count, tiles = sample_case(rank, tp, n, dtype)
        local = torch.empty(n * tiles * 8, device=device, dtype=torch.float32)
        torch.ops.q4_b4_step.partial(x.to(device), local)
        parts = [torch.empty_like(local) for _ in range(tp)]
        dist.all_gather(parts, local)
        out = torch.empty_like(want, device=device)
        accepted = torch.empty_like(count, device=device)
        rejected = torch.empty_like(accepted)
        torch.ops.q4_b4_step.finish(torch.cat(parts), ids.to(device), out, accepted, rejected, tp)
        for ref, result in zip((want, count, 4 - count), (out, accepted, rejected)):
            torch.testing.assert_close(result.cpu(), ref, atol=0, rtol=0)
    print(f"B4_STEP_OK TP{tp} rank={rank} prepare=7 distributed_pick=4", flush=True)
