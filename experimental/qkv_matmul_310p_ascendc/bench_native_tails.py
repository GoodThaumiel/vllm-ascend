# SPDX-License-Identifier: Apache-2.0
"""Test native FP16/NZ linear inputs at aligned and ragged prefill sizes."""

import argparse
import hashlib
import json
from functools import partial
from pathlib import Path

import torch
import torch.nn.functional as F
import torch_npu

from .bench import ND, NZ, K, N, native_linear_from_nd, peak_mib, run_perf

ROWS = (6144, 6145, 7167, 7168, 7680, 7681, 8000, 8001, 8176, 8177, 8184, 8191, 8192)


def native_linear_pad_row(x, weight):
    # This is a physical padding ablation. The returned tensor keeps M rows.
    padded = torch.cat((x, x.new_zeros((1, x.shape[1]))), dim=0)
    return F.linear(padded, weight)[: x.shape[0]]


def native_linear_split_rows(x, weight, split_rows):
    return torch.cat([F.linear(part, weight) for part in x.split(split_rows)], dim=0)


def bench_case(x, weight, device, warmup, repeats, include_pad_row, split_rows):
    routes = {
        "nd": partial(F.linear, x, weight),
        "online_nz": partial(native_linear_from_nd, x, weight),
    }
    if include_pad_row:
        routes["pad_row"] = partial(native_linear_pad_row, x, weight)
    if split_rows and x.shape[0] > split_rows:
        routes["split_rows"] = partial(native_linear_split_rows, x, weight, split_rows)
    digests = {}
    timings = {}
    expected_shape = (x.shape[0], weight.shape[0])
    for name, call in routes.items():
        out = call()
        torch.npu.synchronize()
        if out.shape != expected_shape or out.dtype != torch.float16 or torch_npu.get_npu_format(out) != ND:
            raise AssertionError(f"{name}: unexpected output shape, dtype or format")
        digests[name] = hashlib.sha256(memoryview(out.cpu().contiguous().numpy()).cast("B")).hexdigest()
        del out
        timings[name] = {"rounds": [], "peak_allocated_mib": peak_mib(call, device)}
    if any(digest != digests["nd"] for digest in digests.values()):
        raise AssertionError(f"Output hashes differ at M/N={expected_shape}: {digests}")
    for name in (*routes, *reversed(routes)):
        timings[name]["rounds"].append(run_perf(routes[name], warmup, repeats, clock="wall"))
    return {"rows": x.shape[0], "output_width": weight.shape[0], "output_sha256": digests["nd"], "timings": timings}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", nargs="+", type=int, default=ROWS)
    parser.add_argument("--output-widths", nargs="+", type=int, default=(N,))
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--pad-row", action="store_true", help="Compare temporary ND zero-row padding")
    parser.add_argument("--split-rows", type=int, help="Compare separate native linears on at most this many rows")
    parser.add_argument("--repeats", type=int, default=25)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.rows) < 1 or max(args.rows) > 8192 or args.warmup < 0 or args.repeats < 1:
        parser.error("Expected 1–8192 rows, nonnegative warmup and at least one repeat")
    if any(width <= 0 or width % 16 for width in args.output_widths):
        parser.error("Output widths must be positive multiples of 16")
    if args.split_rows is not None and args.split_rows < 1:
        parser.error("--split-rows must be positive")
    torch.set_num_threads(1)
    device = torch.device(f"npu:{args.device}")
    torch.npu.set_device(device)
    torch.npu.config.allow_internal_format = True
    torch.npu.set_compile_mode(jit_compile=False)
    generator = torch.Generator().manual_seed(42)
    report = {
        "device": torch.npu.get_device_name(device),
        "torch": torch.__version__,
        "torch_npu": torch_npu.__version__,
        "input_width": K,
        "split_rows": args.split_rows,
        "cases": [],
    }
    for width in args.output_widths:
        weight = torch_npu.npu_format_cast((torch.randn(width, K, generator=generator) * K**-0.5).half().to(device), NZ)
        for rows in args.rows:
            x = torch.randn(rows, K, dtype=torch.float16, generator=generator).to(device)
            case = bench_case(x, weight, device, args.warmup, args.repeats, args.pad_row, args.split_rows)
            print(json.dumps(case), flush=True)
            report["cases"].append(case)
    report["status"] = "PASSED"
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
