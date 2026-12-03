# SPDX-License-Identifier: Apache-2.0
"""Compare the prefill extension with native 310P routing and grouped matmul."""

import argparse
import json
import math
import statistics
import time
from pathlib import Path

import torch
import torch_npu

from vllm_ascend._310p.ops.prefill_gmm import (
    dispatch_prequantized,
    prefill_gmm_ops,
    supports_device,
    supports_rows,
    supports_weights,
)


def route(x, ids):
    return torch_npu.npu_moe_init_routing_v2(
        x,
        ids,
        active_num=ids.numel(),
        expert_num=256,
        drop_pad_mode=0,
        active_expert_range=[0, 256],
        quant_mode=-1,
        row_idx_type=0,
    )[:3]


def native(x, weight, scale, groups):
    return torch_npu.npu_quant_grouped_matmul_dequant(
        x=x, quantized_weight=weight, weight_scale=scale, group_list=groups, quant_mode="pertoken"
    )


def measure(callback, warmup, iterations):
    for _ in range(warmup):
        callback()
    torch.npu.synchronize()
    samples = []
    for _ in range(iterations):
        begin = time.perf_counter()
        callback()
        torch.npu.synchronize()
        samples.append((time.perf_counter() - begin) * 1000)
    return statistics.median(samples)


def measure_gmm2(callback, iterations):
    warmup = 5
    for _ in range(warmup):
        callback()
    torch.npu.synchronize()
    start, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
    samples = []
    for _ in range(iterations):
        start.record()
        callback()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end))
    return {
        "gmm2_device_p50_ms": statistics.median(samples),
        "gmm2_device_p90_ms": sorted(samples)[math.ceil(iterations * 0.9) - 1],
        "warmup": warmup,
        "iterations": iterations,
    }


def check_case(
    stage,
    ops,
    weight,
    scale,
    tokens,
    routing,
    device,
    iterations,
    quant_edge_cases=False,
    *,
    gmm2_cutoff="full",
):
    k = weight.shape[-1]
    x = (torch.randn(tokens, k) * 0.15).half()
    if quant_edge_cases:
        # Zero scale, both sides of the 1e-7 scale guard, and INT8 rounding ties.
        x[0].zero_()
        x[1].fill_(2**-17)
        x[2].fill_(2**-16)
        x[3] = (torch.arange(k) % 254 - 127).half() + 0.5
        x[3, -1] = 127
        x[4] = -x[3]
    x = x.to(device)
    row = torch.arange(tokens).unsqueeze(1)
    expert_offset = torch.arange(8) * 29
    if routing == "skewed":
        row = row % 13
    ids = ((row + expert_offset) % 256).int().to(device)
    result = {"stage": stage, "tokens": tokens, "routing": routing, "quant_edge_cases": quant_edge_cases}
    if gmm2_cutoff != "full":
        probe = getattr(ops, f"gmm2_{gmm2_cutoff}_probe")
        sorted_x, _, groups = route(x, ids)
        groups = groups.long()
        result.update(
            gmm2_cutoff=gmm2_cutoff,
            **measure_gmm2(lambda: probe(sorted_x, weight, scale, groups), iterations),
        )
        return result

    def baseline():
        sorted_x, source_to_sorted, groups = route(x, ids)
        return native(sorted_x, weight, scale, groups.long()), source_to_sorted, groups

    def variant():
        if stage == "gmm1":
            q, token_scale, source_to_sorted, groups = dispatch_prequantized(x, ids)
            out = ops.gmm1(q, weight, scale, groups.long(), token_scale)
        else:
            sorted_x, source_to_sorted, groups = route(x, ids)
            out = ops.gmm2(sorted_x, weight, scale, groups.long())
        return out, source_to_sorted, groups

    # Launch with the normal task queue and no synchronization between dispatch and GMM.
    expected, expected_idx, expected_groups = baseline()
    actual, actual_idx, actual_groups = variant()
    torch.npu.synchronize()
    expected_idx, actual_idx = expected_idx.cpu().long(), actual_idx.cpu().long()
    expected_groups, actual_groups = expected_groups.cpu(), actual_groups.cpu()
    expected_counts = torch.bincount(ids.cpu().flatten().long(), minlength=256).cumsum(0)
    torch.testing.assert_close(actual_groups.long(), expected_counts, rtol=0, atol=0)
    torch.testing.assert_close(actual_groups, expected_groups, rtol=0, atol=0)
    torch.testing.assert_close(actual_idx.sort().values, torch.arange(tokens * 8), rtol=0, atol=0)
    sorted_experts = ids.cpu().flatten()[actual_idx.argsort()]
    if not (sorted_experts[1:] >= sorted_experts[:-1]).all():
        raise AssertionError("route metadata does not group the expanded rows by expert")
    if stage == "gmm1":
        q, token_scale, source_to_sorted, _ = dispatch_prequantized(x, ids)
        source_q, source_scale = torch_npu.npu_dynamic_quant(x)
        inverse = source_to_sorted.cpu().long()
        q, token_scale = q.cpu()[inverse], token_scale.cpu()[inverse]
        torch.testing.assert_close(q, source_q.cpu().repeat_interleave(8, dim=0), rtol=0, atol=0)
        torch.testing.assert_close(token_scale, source_scale.cpu().flatten().repeat_interleave(8), rtol=0, atol=0)

    # Bound host storage for large prefill cases, while checking matched source rows.
    errors = {}
    maximum = 0.0
    sum_squared_error = sum_squared_expected = 0.0
    for begin in range(0, tokens * 8, 2048):
        end = begin + 2048
        a = actual.index_select(0, actual_idx[begin:end].int().to(device)).cpu().float()
        b = expected.index_select(0, expected_idx[begin:end].int().to(device)).cpu().float()
        if stage == "gmm2":
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        if not torch.isfinite(a).all() or not torch.isfinite(b).all():
            raise AssertionError("GMM returned non-finite values")
        diff = a - b
        maximum = max(maximum, diff.abs().max().item())
        sum_squared_error += diff.square().sum().item()
        sum_squared_expected += b.square().sum().item()
    errors["max_abs"] = maximum
    errors["relative_l2"] = (sum_squared_error / max(sum_squared_expected, 1e-24)) ** 0.5
    if errors["relative_l2"] > 0.01:
        raise AssertionError(f"{stage} {tokens} {routing}: {errors}")

    result.update(errors)
    if iterations:
        result["native_wall_p50_ms"] = measure(baseline, 3, iterations)
        result["variant_wall_p50_ms"] = measure(variant, 3, iterations)
        if stage == "gmm2":
            sorted_x, _, groups = route(x, ids)
            groups = groups.long()
            result.update(
                gmm2_cutoff=gmm2_cutoff,
                **measure_gmm2(lambda: ops.gmm2(sorted_x, weight, scale, groups), iterations),
            )
    return result


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", required=True, type=Path)
    parser.add_argument("--stage", choices=("gmm1", "gmm2"), required=True)
    parser.add_argument("--device", default=0, type=int)
    parser.add_argument("--tokens", nargs="+", default=[128, 513, 4001, 4096], type=int)
    parser.add_argument("--iterations", default=0, type=int)
    parser.add_argument("--gmm2-cutoff", choices=("full", "quant", "cube", "layout"), default="full")
    parser.add_argument("--quant-edge-cases", action="store_true", help="Check GMM2 scale and rounding boundaries")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if any(not supports_rows(tokens * 8) for tokens in args.tokens):
        parser.error("--tokens must be between 128 and 8192")
    if args.quant_edge_cases and args.stage != "gmm2":
        parser.error("--quant-edge-cases requires --stage gmm2")
    if args.iterations < 0:
        parser.error("--iterations must be non-negative")
    if args.gmm2_cutoff != "full" and (args.stage != "gmm2" or not args.iterations or args.quant_edge_cases):
        parser.error("GMM2 cutoffs require --stage gmm2, positive --iterations and regular inputs")

    torch.set_num_threads(1)
    torch.manual_seed(173)
    device = torch.device(f"npu:{args.device}")
    torch.npu.set_device(device)
    torch.npu.set_compile_mode(jit_compile=False)
    if not supports_device(device):
        raise RuntimeError(f"Expected Ascend310P3, got {torch.npu.get_device_name(device)}")
    torch.ops.load_library(str(args.library.resolve(strict=True)))
    ops = prefill_gmm_ops()
    if args.stage == "gmm2":
        op_name = "gmm2" if args.gmm2_cutoff == "full" else f"gmm2_{args.gmm2_cutoff}_probe"
        if not hasattr(ops, op_name):
            raise RuntimeError(f"Library does not register {op_name}; check -DGMM2_CUTOFF")
    n, k = (512, 2048) if args.stage == "gmm1" else (2048, 256)
    report = {
        "status": "RUNNING",
        "device": torch.npu.get_device_name(device),
        "torch": torch.__version__,
        "torch_npu": torch_npu.__version__,
        "timing_only": args.gmm2_cutoff != "full",
        "cases": [],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    try:
        print(f"{args.stage}: allocate NZ weights and FP32 scales", flush=True)
        weight_nd = torch.empty((256, n, k), dtype=torch.int8, device=device)
        for begin in range(0, 256, 16):
            weight_nd[begin : begin + 16].copy_(torch.randint(-16, 17, (16, n, k), dtype=torch.int8))
        weight = torch_npu.npu_format_cast(weight_nd, 29)
        del weight_nd
        scale = torch.rand(256, n, dtype=torch.float32) * 0.015 + 0.002
        if args.quant_edge_cases:
            # Exercise small VDEQ outputs in each tile, including FP16 subnormals.
            scale[:, ::64] = 2**-16
            scale[:, 1::64] = 2**-20
        scale = scale.to(device)
        if not supports_weights(weight, scale, k=k, n=n):
            raise AssertionError("NZ weight or FP32 scale is incompatible with the service dispatch guard")
        for tokens in args.tokens:
            for routing in ("balanced", "skewed"):
                print(f"{args.stage} tokens={tokens} routing={routing}", flush=True)
                case = check_case(
                    args.stage,
                    ops,
                    weight,
                    scale,
                    tokens,
                    routing,
                    device,
                    args.iterations,
                    args.quant_edge_cases,
                    gmm2_cutoff=args.gmm2_cutoff,
                )
                report["cases"].append(case)
                print(json.dumps(case), flush=True)
    except Exception as exc:
        report.update(status="FAILED", error=repr(exc))
        raise
    else:
        report["status"] = "PASSED"
    finally:
        args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
