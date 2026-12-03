# SPDX-License-Identifier: Apache-2.0
"""Compare the 310P GDN output norm/gate chain with one fused launch."""

import argparse
import json
import math
import statistics
import time
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F
import torch_npu

HEADS = 16
WIDTH = 128
EPS = 1e-6


def stats(actual, expected):
    actual_f = actual.float()
    expected_f = expected.float()
    diff = actual_f - expected_f
    return {
        "max_abs": diff.abs().max().item(),
        "squared_error": diff.square().sum().item(),
        "squared_reference": expected_f.square().sum().item(),
        "exact_mismatches": (actual.view(torch.int16) != expected.view(torch.int16)).count_nonzero().item(),
        "lower_magnitude": (actual_f.abs() < expected_f.abs()).count_nonzero().item(),
        "elements": actual.numel(),
    }


def combine_stats(chunks):
    total = {field: sum(chunk[field] for chunk in chunks) for field in chunks[0]}
    total["max_abs"] = max(chunk["max_abs"] for chunk in chunks)
    total["relative_l2"] = math.sqrt(total.pop("squared_error")) / max(1e-12, math.sqrt(total.pop("squared_reference")))
    return total


def benchmark(calls, warmup, iters):
    for _ in range(warmup):
        for call in calls.values():
            call()
    torch.npu.synchronize()
    samples = {name: {"event_us": [], "host_us": []} for name in calls}
    for iteration in range(iters):
        order = list(calls) if iteration % 2 == 0 else list(reversed(calls))
        for name in order:
            start = torch.npu.Event(enable_timing=True)
            end = torch.npu.Event(enable_timing=True)
            host_start = time.perf_counter_ns()
            start.record()
            calls[name]()
            end.record()
            end.synchronize()
            samples[name]["host_us"].append((time.perf_counter_ns() - host_start) / 1_000)
            samples[name]["event_us"].append(start.elapsed_time(end) * 1_000)
    return {
        name: {
            kind: {"p50": statistics.median(values), "p90": sorted(values)[(9 * len(values) - 1) // 10]}
            for kind, values in series.items()
        }
        for name, series in samples.items()
    }


def run_case(tokens, layout, device, warmup, iters, diagnose):
    x = torch.randn((tokens * HEADS, WIDTH), device=device, dtype=torch.float16)
    # Exercise epsilon, nontrivial gamma and both signs of the gate.
    x[::127].mul_(1e-4)
    weight = torch.randn(WIDTH, device=device, dtype=torch.float16).mul_(0.125).add_(1)
    if layout == "packed":
        backing = torch.randn((tokens, 3 * HEADS * WIDTH), device=device, dtype=torch.float16)
        gate = backing[:, 2 * HEADS * WIDTH :].view(tokens, HEADS, WIDTH)
    else:
        gate = torch.randn_like(x)

    def native():
        norm, _ = torch_npu.npu_rms_norm(x, weight, EPS)
        return norm * F.silu(gate.reshape(-1, WIDTH))

    def fused_fp16():
        return torch.ops.prefill_310p_gated_norm.forward(x, gate, weight, EPS)[0]

    def fused_fp32():
        return torch.ops.prefill_310p_gated_norm.forward(x, gate, weight, EPS, 2)[0]

    def refined_rsqrt():
        return torch.ops.prefill_310p_gated_norm.forward(x, gate, weight, EPS, 3)[0]

    def gate_only():
        norm, _ = torch_npu.npu_rms_norm(x, weight, EPS)
        return torch.ops.prefill_310p_gated_norm.forward(norm, gate, weight, EPS, 4)[0]

    expected = native()
    actual_fp16 = fused_fp16()
    actual_fp32 = fused_fp32()
    actual_refined = refined_rsqrt()
    actual_gate_only = gate_only()
    stages = None
    if diagnose:
        diagnostic_output, stages = torch.ops.prefill_310p_gated_norm.forward(x, gate, weight, EPS, 1)
        native_norm, _ = torch_npu.npu_rms_norm(x, weight, EPS)
        native_gate = F.silu(gate.reshape(-1, WIDTH))
    gate_by_token = gate.view(tokens, HEADS, WIDTH)
    gamma = weight.cpu().float()
    measurements = defaultdict(list)
    diagnostic = defaultdict(list)
    error_counts = dict.fromkeys(("fp16", "fp32", "refined"), 0)
    # Bound the host scratch so the CANN compilation workers can coexist with the reference.
    for start in range(0, tokens, 512):
        end = min(tokens, start + 512)
        rows = slice(start * HEADS, end * HEADS)
        native_cpu = expected[rows].cpu()
        fp16 = actual_fp16[rows].cpu()
        fp32 = actual_fp32[rows].cpu()
        refined = actual_refined[rows].cpu()
        x_f = x[rows].cpu().float()
        norm_ref = x_f * (x_f.square().mean(dim=-1, keepdim=True) + EPS).rsqrt() * gamma
        gate_ref = F.silu(gate_by_token[start:end].cpu().reshape(-1, WIDTH).float())
        ref16 = norm_ref.half() * gate_ref.half()
        ref32 = (norm_ref * gate_ref).half()
        measurements["fused_fp16_vs_native"].append(stats(fp16, native_cpu))
        measurements["fused_fp32_vs_native"].append(stats(fp32, native_cpu))
        measurements["refined_rsqrt_vs_native"].append(stats(refined, native_cpu))
        measurements["gate_only_vs_native"].append(stats(actual_gate_only[rows].cpu(), native_cpu))
        measurements["fused_fp16_vs_math"].append(stats(fp16, ref16))
        measurements["fused_fp32_vs_math"].append(stats(fp32, ref32))
        measurements["refined_rsqrt_vs_math"].append(stats(refined, ref16))
        measurements["native_vs_math"].append(stats(native_cpu, ref16))
        error_counts["fp16"] += outside_tolerance(fp16, ref16)
        error_counts["fp32"] += outside_tolerance(fp32, ref32)
        error_counts["refined"] += outside_tolerance(refined, ref16)
        if stages is not None:
            fused_norm = stages[0, rows].cpu()
            fused_gate = stages[1, rows].cpu()
            diagnostic["diagnostic_vs_fused_fp16"].append(stats(diagnostic_output[rows].cpu(), fp16))
            diagnostic["norm_vs_native"].append(stats(fused_norm, native_norm[rows].cpu()))
            diagnostic["gate_vs_native"].append(stats(fused_gate, native_gate[rows].cpu()))
            diagnostic["multiply_vs_cpu"].append(stats(fp16, fused_norm * fused_gate))
    result = {
        "tokens": tokens,
        "layout": layout,
        "shape": list(x.shape),
        "gate_stride": list(gate.stride()),
        "gate_offset": gate.storage_offset(),
        **{key: combine_stats(value) for key, value in measurements.items()},
        "math_outside_tolerance": error_counts,
    }
    if diagnostic:
        result["diagnostic"] = {key: combine_stats(value) for key, value in diagnostic.items()}
    if iters:
        calls = {
            "native": native,
            "fused_fp16": fused_fp16,
            "fused_fp32": fused_fp32,
            "refined_rsqrt": refined_rsqrt,
            "gate_only": gate_only,
        }
        result["time"] = benchmark(calls, warmup, iters)
    return result


def outside_tolerance(actual, expected):
    return (~torch.isclose(actual.float(), expected.float(), rtol=2**-8, atol=2**-12)).count_nonzero().item()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--tokens", nargs="+", type=int, default=[6144, 8192])
    parser.add_argument("--layouts", nargs="+", choices=("dense", "packed"), default=["dense", "packed"])
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--diagnose", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    torch.set_num_threads(1)
    device = torch.device(f"npu:{args.device}")
    torch.npu.set_device(device)
    torch.manual_seed(8192)
    torch.ops.load_library(str(args.library.resolve(strict=True)))
    result = {
        "torch": torch.__version__,
        "torch_npu": torch_npu.__version__,
        "device": torch.npu.get_device_name(args.device),
        "warmup": args.warmup,
        "iterations": args.iters,
        "cases": [],
    }
    for tokens in args.tokens:
        for layout in args.layouts:
            case = run_case(tokens, layout, device, args.warmup, args.iters, args.diagnose)
            result["cases"].append(case)
            print(json.dumps(case), flush=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
