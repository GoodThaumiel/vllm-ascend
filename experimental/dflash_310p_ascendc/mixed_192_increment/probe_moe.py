# SPDX-License-Identifier: Apache-2.0
"""Measure native vs indexed GMM1 in 310P3 mixed MoE with identical GMM2."""

import argparse
import json
from pathlib import Path
from statistics import median
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch_npu

from experimental.gmm_310p_ascendc.bench_moe_chain import make_weights, measure
from experimental.gmm_310p_ascendc.smoke import native
from vllm_ascend._310p.ops import prefill_gmm as gmm

# Total MoE rows include both speculative verify and prefill rows.
CASES = {
    906: (63, (528,)),
    1024: (56, (688,)),
    1914: (63, (1536,)),
}


def router_inputs(rows, layout, device):
    tokens = torch.arange(rows)
    if layout == "skewed":
        tokens = tokens % 13
    indices = ((tokens[:, None] + 29 * torch.arange(8)) % 256).int().to(device)
    probabilities = (
        torch.softmax(torch.linspace(1, -1, 8), dim=0).half().repeat(rows, 1).to(device)
    )
    return indices, probabilities


def metrics(actual, expected):
    actual, expected = actual.cpu(), expected.cpu()
    assert torch.isfinite(actual).all() and torch.isfinite(expected).all()
    change = actual.float() - expected.float()
    return {
        "max_abs": change.abs().max().item(),
        "relative_l2": (
            change.norm() / expected.float().norm().clamp_min(1e-12)
        ).item(),
        "bitwise": torch.equal(actual.view(torch.int16), expected.view(torch.int16)),
    }


def run_case(rows, layout, weights, device, args):
    x = torch.randn(rows, 2048, dtype=torch.float16).mul_(0.125).to(device)
    ids, probs = router_inputs(rows, layout, device)
    first, second = weights
    ops = gmm.prefill_gmm_ops()

    def reference_route():
        expanded, inverse, group_list, _ = torch_npu.npu_moe_init_routing_v2(
            x,
            ids,
            active_num=rows * gmm.TOP_K,
            expert_num=gmm.EXPERTS,
            active_expert_range=[0, gmm.EXPERTS],
            drop_pad_mode=0,
            quant_mode=-1,
            row_idx_type=0,
        )
        group_list = group_list.long()
        hidden = native(expanded, *first, group_list)
        return torch_npu.npu_swiglu(hidden), group_list, inverse

    def indexed_route():
        quantized, sorted_scale, inverse, group_list, source_rows = (
            gmm.prepare_prequantized(x, ids)
        )
        group_list = group_list.long()
        hidden = ops.gmm1_indexed(
            quantized, *first, group_list, sorted_scale, source_rows
        )
        return torch_npu.npu_swiglu(hidden), group_list, inverse

    def exact_indexed_route():
        # One six-row pad gives the final scale write a whole 32-byte block.
        padded = torch.cat((x, x.new_zeros((6, x.shape[1]))))
        quantized, scales = torch.ops.replayssm_310p_gmm1_exact.prequant(padded)
        inverse, group_list, _, source_rows = torch.ops.prefill_310p_route.stable_maps(
            ids
        )
        group_list = group_list.long()
        sorted_scale = scales.index_select(0, source_rows)
        hidden = ops.gmm1_indexed(
            quantized[:rows], *first, group_list, sorted_scale, source_rows
        )
        return torch_npu.npu_swiglu(hidden), group_list, inverse

    def chain(route):
        hidden, groups, inverse = route()
        down = ops.gmm2(hidden, *second, groups)
        return torch_npu.npu_moe_token_unpermute(down, inverse.abs(), probs=probs)

    def histogram_metadata(inverse, group_list):
        counts = torch.bincount(ids.cpu().flatten().long(), minlength=gmm.EXPERTS)
        sorted_rows = inverse.cpu().flatten().long()
        torch.testing.assert_close(
            torch.sort(sorted_rows).values, torch.arange(rows * gmm.TOP_K)
        )
        permuted_ids = torch.empty_like(sorted_rows).scatter_(
            0, sorted_rows, ids.cpu().flatten().long()
        )
        torch.testing.assert_close(
            permuted_ids, torch.repeat_interleave(torch.arange(gmm.EXPERTS), counts)
        )
        torch.testing.assert_close(group_list.cpu(), counts.cumsum(0))

    with (
        patch.object(gmm, "GMM1_MIN_PREFILL_TOKENS", 906),
        patch.object(gmm, "target_prefill", return_value=True),
        patch.object(
            gmm,
            "get_ascend_config",
            return_value=SimpleNamespace(prefill_moe_route_metadata=True),
        ),
    ):
        routes = {"native_gmm1": reference_route, "indexed_gmm1": indexed_route}
        if args.exact_library is not None and rows == 906:
            routes["exact_indexed_gmm1"] = exact_indexed_route
        for route in routes.values():
            _, groups, inverse = route()
            histogram_metadata(inverse, groups)
        expected = chain(reference_route)
        accuracy = {
            name: metrics(chain(route), expected) for name, route in routes.items()
        }
        samples = {}
        for scope in ("routing_gmm1_swiglu", "through_gmm2_unpermute"):
            timings = {name: [] for name in routes}
            for order in (list(routes), list(reversed(routes))):
                for name in order:
                    route = routes[name]
                    call = (
                        route
                        if scope == "routing_gmm1_swiglu"
                        else (lambda route=route: chain(route))
                    )
                    timings[name].append(measure(call, args.warmup, args.repeats))
            samples[scope] = {
                name: {
                    metric: {
                        q: median(result[metric][q] for result in trials)
                        for q in ("p50_ms", "p90_ms")
                    }
                    for metric in ("device", "wall")
                }
                for name, trials in timings.items()
            }
    verify, prefills = CASES[rows]
    return {
        "rows": rows,
        "verify_requests": verify,
        "verify_width": 6,
        "prefill_lengths": prefills,
        "routing": layout,
        "accuracy": accuracy,
        "timing": samples,
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--exact-library", type=Path)
    parser.add_argument(
        "--rows", type=int, nargs="+", choices=tuple(CASES), default=tuple(CASES)
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(310906)
    device = torch.device(f"npu:{args.device}")
    torch.npu.set_device(device)
    torch.npu.set_compile_mode(jit_compile=False)
    mm = gmm.load_prefill_gmm_library()
    route = gmm.load_prefill_route_library()
    if (
        mm is None
        or route is None
        or not gmm.operators_registered("prefill_310p_route", "stable_maps")
    ):
        raise RuntimeError(
            "The current GMM scalar and stable route-map bundle is required"
        )
    if args.exact_library is not None:
        torch.ops.load_library(str(args.exact_library.resolve(strict=True)))
    weights = (make_weights(512, 2048, device), make_weights(2048, 256, device))
    report = {
        "status": "RUNNING",
        "device": torch.npu.get_device_name(device),
        "torch": torch.__version__,
        "torch_npu": torch_npu.__version__,
        "gmm_library": str(mm),
        "route_library": str(route),
        "exact_library": str(args.exact_library)
        if args.exact_library is not None
        else None,
        "warmup": args.warmup,
        "repeats": args.repeats,
        "cases": [],
    }
    for rows in args.rows:
        for layout in ("balanced", "skewed"):
            result = run_case(rows, layout, weights, device, args)
            report["cases"].append(result)
            print(json.dumps(result), flush=True)
            args.output.write_text(json.dumps(report, indent=2) + "\n")
    passed = all(
        case["accuracy"]["indexed_gmm1"]["relative_l2"] <= 0.015
        for case in report["cases"]
    )
    if args.exact_library is not None and 906 in args.rows:
        passed = passed and all(
            case["accuracy"]["exact_indexed_gmm1"]["bitwise"]
            for case in report["cases"]
            if case["rows"] == 906
        )
    report["status"] = "PASSED" if passed else "FAILED"
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    if report["status"] == "FAILED":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
