# SPDX-License-Identifier: Apache-2.0
"""Compare indexing INT8 activations before or inside the 310P prefill GMM1."""

import argparse
import json
import math
import statistics
from pathlib import Path

import torch
import torch_npu


def measure(callback, warmup, repeats):
    for _ in range(warmup):
        callback()
    torch.npu.synchronize()
    begin, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
    samples = []
    for _ in range(repeats):
        begin.record()
        callback()
        end.record()
        end.synchronize()
        samples.append(begin.elapsed_time(end))
    return {"p50_ms": statistics.median(samples), "p90_ms": sorted(samples)[math.ceil(repeats * 0.9) - 1]}


def route(tokens, kind, device):
    row = torch.arange(tokens)
    if kind == "skewed":
        row = row % 13
    ids = ((row[:, None] + 29 * torch.arange(8)) % 256).flatten()
    if kind == "all_one":
        ids.zero_()
    row_map = (ids.argsort(stable=True) // 8).int().to(device)
    groups = ids.bincount(minlength=256).cumsum(0).to(device)
    return row_map, groups


def exact(actual, expected):
    for start in range(0, actual.shape[0], 1024):
        lhs, rhs = (t[start : start + 1024].cpu() for t in (actual, expected))
        assert lhs.isfinite().all() and rhs.isfinite().all()
        torch.testing.assert_close(lhs.view(torch.int16), rhs.view(torch.int16), rtol=0, atol=0)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tokens", type=int, nargs="+", default=[128, 513, 6144, 8192])
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=20)
    args = parser.parse_args()
    if any(not 128 <= tokens <= 8192 for tokens in args.tokens):
        parser.error("GMM1 supports 128–8192 source tokens")
    if args.warmup < 0 or args.repeats < 1:
        parser.error("require nonnegative warmup and positive repeats")
    torch.set_num_threads(1)
    torch.manual_seed(5744)
    device = torch.device(f"npu:{args.device}")
    torch.npu.set_device(device)
    torch.npu.set_compile_mode(jit_compile=False)
    torch.ops.load_library(str(args.library.resolve(strict=True)))
    weights_nd = torch.empty((256, 512, 2048), dtype=torch.int8, device=device)
    for first in range(0, 256, 16):
        weights_nd[first : first + 16].copy_(torch.randint(-16, 17, (16, 512, 2048), dtype=torch.int8))
    weights = torch_npu.npu_format_cast(weights_nd, 29)
    del weights_nd
    weight_scale = (0.002 + 0.015 * torch.rand(256, 512)).to(device)
    ops = torch.ops.replayssm_310p_prefill_gmm
    with args.output.open("w") as report:
        for n in args.tokens:
            q = torch.randint(-127, 128, (n, 2048), dtype=torch.int8).to(device)
            token_scale = (0.001 + 0.001 * torch.rand(n, dtype=torch.float32)).to(device)
            for distribution in ("balanced", "skewed", "all_one"):
                row_map, groups = route(n, distribution, device)
                sorted_scale = token_scale.index_select(0, row_map)

                def baseline(q=q, row_map=row_map, groups=groups, sorted_scale=sorted_scale):
                    return ops.gmm1(q.index_select(0, row_map), weights, weight_scale, groups, sorted_scale)

                def candidate(q=q, row_map=row_map, groups=groups, sorted_scale=sorted_scale):
                    return ops.gmm1_indexed(q, weights, weight_scale, groups, sorted_scale, row_map)

                exact(candidate(), baseline())
                samples = {"baseline": [], "indexed": []}
                functions = {"baseline": baseline, "indexed": candidate}
                for name in ("baseline", "indexed", "indexed", "baseline"):
                    samples[name].append(measure(functions[name], args.warmup, args.repeats))
                case = {"tokens": n, "expanded": n * 8, "routing": distribution, "exact": True, "samples": samples}
                print(json.dumps(case), file=report, flush=True)
                print(f"{n} {distribution}: exact", flush=True)


if __name__ == "__main__":
    main()
