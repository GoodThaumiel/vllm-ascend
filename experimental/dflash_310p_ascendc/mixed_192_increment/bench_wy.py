# SPDX-License-Identifier: Apache-2.0
"""Isolate Compute WY on the prefill rows of representative mixed K5 batches."""

import argparse
import hashlib
import json
import math
import statistics
import time
from pathlib import Path

import torch
import torch_npu

VERIFY_WIDTH = 6
CHUNK = 64
WY_NAMES = ("q", "k", "w", "u", "g")
CASES = {
    "906_tail": (63, (528,)),
    "1914_prefix": (63, (1536,)),
    "7600_mixed": (60, (1792, 1792, 1792, 1864)),
    "8192_mixed_light_tails": (60, (1984, 1984, 1920, 1944)),
    "8192_mixed_heavy_tails": (60, (1921, 1921, 1985, 2005)),
}


def inputs(tokens, seed):
    rng = torch.Generator().manual_seed(seed)
    q, k = (
        torch.nn.functional.normalize(
            torch.randn(1, tokens, 8, 128, generator=rng), dim=-1
        ).half()
        for _ in range(2)
    )
    v = (torch.randn(1, tokens, 16, 128, generator=rng) * 0.1).half()
    g = -torch.rand(1, tokens, 16, generator=rng) * 0.2
    beta = (0.1 + 0.8 * torch.rand(1, tokens, 16, generator=rng)).half()
    return q, k, v, g, beta


def make_padded(lengths):
    by_seq = (inputs(size, seed=612 + i) for i, size in enumerate(lengths))
    padded = []
    chunk_rows = []
    for size, tensors in zip(lengths, by_seq, strict=True):
        full, tail = divmod(size, CHUNK)
        chunk_rows.extend([CHUNK] * full)
        if tail:
            chunk_rows.append(tail)
        pad = -size % CHUNK
        padded.append(
            tuple(
                torch.cat((t, t.new_zeros((1, pad, *t.shape[2:]))), dim=1)
                for t in tensors
            )
        )
    return tuple(
        torch.cat(parts, dim=1) for parts in zip(*padded, strict=True)
    ), chunk_rows


def take_chunks(tensor, chunk_indices, *, token_dim):
    return torch.cat(
        [tensor.narrow(token_dim, i * CHUNK, CHUNK) for i in chunk_indices],
        dim=token_dim,
    )


def oracle(q, k, v, g, beta):
    q = q.transpose(1, 2).contiguous()
    k = k.transpose(1, 2).contiguous()
    vh, tokens = v.shape[2], q.shape[2]
    key = (
        k.repeat_interleave(vh // k.shape[1], dim=1)
        .float()
        .reshape(1, vh, -1, CHUNK, 128)
    )
    value = v.transpose(1, 2).float().reshape_as(key)
    cum_g = g.transpose(1, 2).reshape(1, vh, -1, CHUNK).cumsum(-1)
    beta = beta.transpose(1, 2).float().reshape_as(cum_g).unsqueeze(-1)
    gram = (key * beta) @ key.transpose(-1, -2)
    decay = (cum_g.unsqueeze(-1) - cum_g.unsqueeze(-2)).tril().exp()
    lower = torch.eye(CHUNK) + (gram * decay).tril(diagonal=-1)
    w = torch.linalg.solve_triangular(
        lower, key * beta * cum_g.exp().unsqueeze(-1), upper=False
    )
    u = torch.linalg.solve_triangular(lower, value * beta, upper=False)
    return (
        q,
        k,
        w.reshape(1, vh, tokens, 128).half(),
        u.reshape(1, vh, tokens, 128).half(),
        cum_g.flatten(2),
    )


def error(actual, expected):
    actual, expected = actual.float(), expected.float()
    delta = actual - expected
    relative_l2 = (delta.norm() / expected.norm().clamp_min(1e-12)).item()
    if not math.isfinite(relative_l2) or relative_l2 > 0.01:
        raise AssertionError(f"CPU oracle relative L2 {relative_l2} exceeds 0.01")
    return {"max_abs": delta.abs().max().item(), "relative_l2": relative_l2}


def digest(tensor):
    return hashlib.sha256(memoryview(tensor.contiguous().numpy()).cast("B")).hexdigest()


def bench(call, warmup, repeats):
    for _ in range(warmup):
        call()
    torch.npu.synchronize()
    start = torch.npu.Event(enable_timing=True)
    end = torch.npu.Event(enable_timing=True)
    device, wall = [], []
    for _ in range(repeats):
        stamp = time.perf_counter_ns()
        start.record()
        call()
        end.record()
        end.synchronize()
        wall.append((time.perf_counter_ns() - stamp) / 1_000_000)
        device.append(start.elapsed_time(end))
    p90 = math.ceil(0.9 * repeats) - 1
    return {
        "device_p50_ms": statistics.median(device),
        "device_p90_ms": sorted(device)[p90],
        "wall_p50_ms": statistics.median(wall),
        "wall_p90_ms": sorted(wall)[p90],
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--reverse", action="store_true")
    args = parser.parse_args()
    if args.repeats < 1 or args.warmup < 0:
        parser.error("--warmup must be nonnegative and --repeats must be positive")
    device = torch.device("npu:0")
    torch.npu.set_device(device)
    torch.ops.load_library(str(args.library.resolve(strict=True)))
    ops = torch.ops.replayssm_310p_compute_wy
    print(
        json.dumps(
            {
                "library": str(args.library),
                "device": torch.npu.get_device_name(device),
                "torch": torch.__version__,
                "torch_npu": torch_npu.__version__,
            }
        ),
        flush=True,
    )
    cases = list(CASES.items())
    for name, (verify_requests, lengths) in reversed(cases) if args.reverse else cases:
        host, chunk_rows = make_padded(lengths)
        tensors = tuple(t.to(device) for t in host)
        # WY has no cross-chunk recurrence. Check all ragged tails and both
        # ends against Torch while keeping CPU golden memory bounded.
        reference_chunks = [
            i
            for i, n in enumerate(chunk_rows)
            if n < CHUNK or i in (0, len(chunk_rows) - 1)
        ]
        reference_inputs = [take_chunks(t, reference_chunks, token_dim=1) for t in host]
        expected = oracle(*reference_inputs)
        def call(tensors=tensors):
            return ops.prepare(*tensors, CHUNK)

        actual = tuple(t.cpu() for t in call())
        reference_actual = [
            take_chunks(t, reference_chunks, token_dim=2) for t in actual
        ]
        for index in (0, 1, 4):
            tolerance = 1e-5 if index == 4 else 0
            torch.testing.assert_close(
                reference_actual[index],
                expected[index],
                rtol=tolerance,
                atol=tolerance,
            )
        accuracy = {
            key: error(reference_actual[i], expected[i])
            for i, key in ((2, "w"), (3, "u"))
        }
        hashes = {key: digest(t) for key, t in zip(WY_NAMES, actual, strict=True)}
        report = {
            "name": name,
            "lengths": lengths,
            "mixed_target_rows": sum(lengths) + verify_requests * VERIFY_WIDTH,
            "verify_rows_excluded": verify_requests * VERIFY_WIDTH,
            "padded_rows": host[0].shape[1],
            "tail_rows": [n for n in chunk_rows if n != CHUNK],
            "reference_chunks": reference_chunks,
            "warmup": args.warmup,
            "repeats": args.repeats,
            "accuracy": accuracy,
            "fingerprint": hashes,
            **bench(call, args.warmup, args.repeats),
            "status": "PASSED",
        }
        print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
