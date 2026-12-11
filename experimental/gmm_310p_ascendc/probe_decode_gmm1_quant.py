# SPDX-License-Identifier: Apache-2.0
"""Identify native 310P GMM1 quantization with one-hot weight projections."""

import argparse
import json
import traceback
from pathlib import Path
from statistics import median
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch_npu

from experimental.gmm_310p_ascendc.bench_decode_graph import (
    capture_graphs,
    graph_p50,
    paired_graph_p50,
    set_router_inputs,
)
from experimental.gmm_310p_ascendc.bench_moe_chain import make_weights
from experimental.gmm_310p_ascendc.smoke import native, route
from vllm_ascend._310p.ops.prefill_gmm import (
    EXPERTS,
    SMALL_MIXED_ROWS,
    TOP_K,
    prefill_gmm_ops,
    quantize_gmm1_activations as exact_quant_candidate,
    source_tokens_by_sorted_row,
)

ROWS, K, N = 384, 2048, 512
MIN_SCALE = 1e-7


def projection_weights(offset, device):
    matrix = torch.zeros((N, K), dtype=torch.int8)
    index = torch.arange(N)
    matrix[index, index + offset] = 1
    weights = matrix.expand(EXPERTS, -1, -1).contiguous().to(device)
    return torch_npu.npu_format_cast(weights, 29)


def errors(actual, expected):
    delta = actual.float() - expected.float()
    return {
        "mismatches": int((actual != expected).sum()),
        "max_abs": float(delta.abs().max()),
        "relative_l2": float(delta.norm() / expected.float().norm().clamp_min(1e-12)),
    }


def run(device, repeats, report):
    generator = torch.Generator().manual_seed(3101)
    cpu = torch.randn((ROWS, K), dtype=torch.float16, generator=generator) * 0.125
    # The last three rows also check the zero/tiny-scale guard and the range edge.
    cpu[-3].zero_()
    cpu[-2].fill_(2**-17)
    cpu[-1, :8] = torch.tensor([0, 0.5, -0.5, 0.25, -0.25, 0.125, -0.125, 0.375])
    x = cpu.to(device)
    ids = (torch.arange(ROWS)[:, None] + 29 * torch.arange(TOP_K)) % EXPERTS
    ids = ids.int().to(device)
    routed, reverse, groups = route(x, ids)
    groups = groups.long()
    row_map = source_tokens_by_sorted_row(reverse)
    cpu_map = row_map.cpu().long()
    torch.testing.assert_close(routed.cpu(), cpu[cpu_map], rtol=0, atol=0)

    ops = prefill_gmm_ops()
    cpu_q, cpu_scales = exact_quant_candidate(cpu)
    device_q, device_scales = exact_quant_candidate(x)
    dynamic_q, dynamic_scales = torch_npu.npu_dynamic_quant(x)
    quant = {
        "dynamic_quant": (dynamic_q, dynamic_scales),
        "native_math_device": (device_q, device_scales),
        "native_math_cpu": (cpu_q.to(device), cpu_scales.to(device)),
    }
    sorted_scales = cpu_scales[cpu_map]
    ones = torch.ones((EXPERTS, N), dtype=torch.float32, device=device)
    report["projection"] = []
    for offset in range(0, K, N):
        print(f"[gmm1-quant] one-hot projection columns {offset}:{offset + N}", flush=True)
        weights = projection_weights(offset, device)
        reference = native(routed, weights, ones, groups).cpu()
        expected_q = (reference.float() / sorted_scales.clamp_min(MIN_SCALE)[:, None]).round().to(torch.int8)
        recovered = (expected_q.float() * sorted_scales[:, None]).half()
        result = {"first_column": offset, "native_q_reconstruction": errors(recovered, reference), "variants": {}}
        for name, (values, scales) in quant.items():
            sorted_q = values.index_select(0, row_map)
            scales = scales.reshape(-1).index_select(0, row_map)
            plain = ops.gmm1(sorted_q, weights, ones, groups, scales).cpu()
            indexed = ops.gmm1_indexed(values, weights, ones, groups, scales, row_map).cpu()
            result["variants"][name] = {
                "q_vs_recovered": errors(sorted_q.cpu()[:, offset : offset + N], expected_q),
                "scale_vs_native_math": errors(scales.cpu(), sorted_scales),
                "indexed_vs_contiguous": errors(indexed, plain),
                "projected_vs_native": errors(indexed, reference),
            }
        report["projection"].append(result)
        del weights

    weight, weight_scales = make_weights(N, K, device)
    reference = native(routed, weight, weight_scales, groups).cpu()
    report["random_weights"] = {}
    for name, (values, scales) in quant.items():
        sorted_q = values.index_select(0, row_map)
        scales = scales.reshape(-1).index_select(0, row_map)
        indexed = ops.gmm1_indexed(values, weight, weight_scales, groups, scales, row_map).cpu()
        plain = ops.gmm1(sorted_q, weight, weight_scales, groups, scales).cpu()
        report["random_weights"][name] = {
            "up_vs_native": errors(indexed, reference),
            "indexed_vs_contiguous": errors(indexed, plain),
        }

    def up(quantize):
        q, scales = quantize(x)
        return ops.gmm1_indexed(q, weight, weight_scales, groups, scales.reshape(-1).index_select(0, row_map), row_map)

    # Route sorting is fixed here. Quantization and FP32 scale gathering are
    # inside the accelerated graph so their cost is visible.
    report["up_graph_p50_ms"] = paired_graph_p50(
        {
            "native": lambda: native(routed, weight, weight_scales, groups),
            "indexed_dynamic_quant": lambda: up(torch_npu.npu_dynamic_quant),
            "indexed_native_math": lambda: up(exact_quant_candidate),
        },
        repeats,
    )


def moe_with_exact_gmm1(x, logits, weights, mode):
    up_weights, down_weights = weights
    ops = prefill_gmm_ops()
    probabilities, ids = logits.softmax(dim=-1).topk(TOP_K, dim=-1)
    probabilities = probabilities / probabilities.sum(dim=-1, keepdim=True)
    ids = ids.int()
    if mode == "native_up":
        expanded, reverse, groups = route(x, ids)
        groups = groups.long()
        up = native(expanded, *up_weights, groups)
    else:
        q, scales = exact_quant_candidate(x)
        if mode == "indexed_maps":
            reverse, groups, _, sorted_rows = torch.ops.prefill_310p_route.stable_maps(ids)
        else:
            _, reverse, groups = route(x.new_zeros((ROWS, 32)), ids)
            sorted_rows = source_tokens_by_sorted_row(reverse)
        groups = groups.long()
        up = ops.gmm1_indexed(q, *up_weights, groups, scales.index_select(0, sorted_rows), sorted_rows)
    activated = torch_npu.npu_swiglu(up)
    down = ops.gmm2(activated, *down_weights, groups)
    out = torch_npu.npu_moe_token_unpermute(down, reverse.abs(), probs=probabilities)
    return out, ids, probabilities, groups


def run_moe(device, repeats, report):
    x = torch.empty((ROWS, K), dtype=torch.float16, device=device)
    logits = torch.empty((ROWS, EXPERTS), dtype=torch.float16, device=device)
    weights = (make_weights(N, K, device), make_weights(K, N // 2, device))

    def forward(mode):
        out, ids, _, groups = moe_with_exact_gmm1(x, logits, weights, mode)
        return out, ids, groups

    modes = ["native_up", "indexed_native_math"]
    if hasattr(torch.ops.prefill_310p_route, "stable_maps"):
        modes.append("indexed_maps")
    set_router_inputs(x, logits, 0, "balanced")
    graphs = capture_graphs({name: lambda name=name: forward(name) for name in modes})
    report["moe"] = {}
    for seed, profile in enumerate(("balanced", "skewed", "boundary"), start=1):
        set_router_inputs(x, logits, seed, profile)
        baseline, baseline_ids, baseline_groups = (t.cpu() for t in forward("native_up"))
        results = {}
        for name, (graph, outputs) in graphs.items():
            graph.replay()
            actual, ids, groups = (t.cpu() for t in outputs)
            for eager, capture in zip(forward(name), (actual, ids, groups), strict=True):
                torch.testing.assert_close(eager.cpu(), capture, rtol=0, atol=0)
            torch.testing.assert_close(ids, baseline_ids, rtol=0, atol=0)
            torch.testing.assert_close(groups, baseline_groups, rtol=0, atol=0)
            results[name] = errors(actual, baseline)
        for name, ms in graph_p50(graphs, repeats).items():
            results[name]["p50_ms"] = ms
        report["moe"][profile] = results
        print(f"[gmm1-quant] full MoE {profile}: {results}", flush=True)


def run_service(device, repeats, report, *, mixed=False):
    """Exercise the service router, quant-method and dispatcher on one rank."""
    from vllm.config import CUDAGraphMode
    from vllm.forward_context import BatchDescriptor, ForwardContext, override_forward_context

    from vllm_ascend import ascend_config
    from vllm_ascend._310p.fused_moe.grouped_topk_router import AscendGroupedTopKRouter310
    from vllm_ascend._310p.fused_moe.moe_comm_method import AllGatherCommImpl310
    from vllm_ascend._310p.fused_moe.token_dispatcher import TokenDispatcherWithAllGather310
    from vllm_ascend._310p.quantization.methods import w8a8_dynamic

    rows = SMALL_MIXED_ROWS if mixed else ROWS
    x = torch.empty((rows, K), dtype=torch.float16, device=device)
    logits = torch.empty((rows, EXPERTS), dtype=torch.float16, device=device)
    w1, s1 = make_weights(N, K, device)
    w2, s2 = make_weights(K, N // 2, device)
    layer = SimpleNamespace(
        w13_weight=w1, w13_weight_scale=s1, w2_weight=w2, w2_weight_scale=s2,
        ascend_expert_map=None, global_redundant_expert_num=0, ascend_mc2_mask=None,
        apply_router_weight_on_input=False, ascend_pertoken_scale=None, activation="silu",
    )
    dispatcher = TokenDispatcherWithAllGather310(top_k=TOP_K, num_experts=EXPERTS, num_local_experts=EXPERTS)
    communicate = object.__new__(AllGatherCommImpl310)
    communicate.moe_config = None
    communicate.token_dispatcher = dispatcher
    quant_method = object.__new__(w8a8_dynamic.AscendW8A8DynamicFusedMoEMethod310)
    quant_method.prefill_gmm_tp2 = True
    quant_method.in_dtype = torch.float16
    router = AscendGroupedTopKRouter310(TOP_K, EXPERTS, None, None)
    cfg = ascend_config.AscendConfig(
        decode_probe_gmm2=True,
        decode_probe_moe_router=True,
        sparse_kv_offload_config=ascend_config.SparseKVOffloadConfig(),
    )
    metadata = {"gdn": SimpleNamespace(
        num_prefills=1, num_prefill_tokens=528, num_spec_decodes=63, num_spec_decode_tokens=378
    )} if mixed else {}
    context = ForwardContext(
        no_compile_layers={}, attn_metadata=metadata, slot_mapping={},
        cudagraph_runtime_mode=CUDAGraphMode.NONE if mixed else CUDAGraphMode.FULL,
        batch_descriptor=BatchDescriptor(num_tokens=rows, num_reqs=64, uniform=not mixed),
    )
    context.moe_comm_method = communicate
    original_dispatch = dispatcher.token_dispatch
    indexed_calls = []

    def observe_dispatch(token_dispatch_input):
        result = original_dispatch(token_dispatch_input)
        indexed = result.gmm1_source_rows is not None
        indexed_calls.append(indexed)
        assert (result.hidden_states.dtype == torch.int8) == indexed
        return result

    def forward(enabled):
        if mixed:
            cfg.prefill_moe_exact_small_mixed = enabled
        else:
            cfg.decode_probe_gmm1 = enabled
        probability, ids = router._compute_routing(x, logits, None)
        before = len(indexed_calls)
        output = quant_method.apply(layer, x, probability, ids, None, None)
        assert len(indexed_calls) == before + 1
        assert indexed_calls[-1] == enabled, "Unexpected GMM1 dispatcher hit or fallback"
        return output.routed_out, ids

    def measure_eager():
        p50 = {}
        for name, enabled in (("native_up", False), ("indexed_up", True)):
            for _ in range(4):
                forward(enabled)
            torch.npu.synchronize()
            timings = []
            for _ in range(repeats):
                begin = perf_counter()
                forward(enabled)
                torch.npu.synchronize()
                timings.append((perf_counter() - begin) * 1e3)
            p50[name] = median(timings)
        return p50

    report["service_adapter"] = {}
    with (
        override_forward_context(context),
        patch.object(ascend_config, "_ASCEND_CONFIG", cfg),
        patch.object(w8a8_dynamic, "get_tensor_model_parallel_rank", return_value=0),
        patch.object(dispatcher, "token_dispatch", observe_dispatch),
    ):
        set_router_inputs(x, logits, 0, "balanced")
        if not mixed:
            graphs = capture_graphs({"native_up": lambda: forward(False), "indexed_up": lambda: forward(True)})
        for seed, profile in enumerate(("balanced", "skewed", "boundary"), start=1):
            set_router_inputs(x, logits, seed, profile)
            baseline, baseline_ids = (t.cpu() for t in forward(False))
            if mixed:
                out, ids = (t.cpu() for t in forward(True))
                torch.testing.assert_close(out, baseline, rtol=0, atol=0)
                torch.testing.assert_close(ids, baseline_ids, rtol=0, atol=0)
                p50 = measure_eager()
            else:
                for graph, outputs in graphs.values():
                    graph.replay()
                    out, ids = (t.cpu() for t in outputs)
                    torch.testing.assert_close(out, baseline, rtol=0, atol=0)
                    torch.testing.assert_close(ids, baseline_ids, rtol=0, atol=0)
                p50 = graph_p50(graphs, repeats)
            report["service_adapter"][profile] = {"bitwise": True, "p50_ms": p50}
        # An installed bundle from an earlier image may lack the mapping op.
        probability, ids = router._compute_routing(x, logits, None)
        cfg.decode_probe_gmm1 = True
        cfg.prefill_moe_exact_small_mixed = mixed
        with patch.object(torch.ops, "prefill_310p_route", SimpleNamespace()):
            fallback = quant_method.apply(layer, x, probability, ids, None, None)
        assert not indexed_calls[-1]
        torch.testing.assert_close(fallback.routed_out.cpu(), baseline, rtol=0, atol=0)
    report["service_adapter"]["older_bundle_fallback_bitwise"] = True


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--route-library", type=Path)
    parser.add_argument("--exact-library", type=Path)
    parser.add_argument("--phase", choices=("quant", "moe", "service"), default="quant")
    parser.add_argument("--repeats", type=int, default=25)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    report = {
        "tokens": SMALL_MIXED_ROWS if args.exact_library is not None else ROWS,
        "routed_rows": (SMALL_MIXED_ROWS if args.exact_library is not None else ROWS) * TOP_K,
        "weight_shape": [EXPERTS, N, K],
        "torch": torch.__version__,
        "torch_npu": torch_npu.__version__,
        "repeats": args.repeats,
    }
    try:
        torch.set_num_threads(1)
        torch.manual_seed(310)
        device = torch.device(f"npu:{args.device}")
        torch.npu.set_device(device)
        torch.npu.set_compile_mode(jit_compile=False)
        report["device"] = torch.npu.get_device_name(device)
        library = args.library.resolve(strict=True)
        report["library"] = str(library)
        torch.ops.load_library(str(library))
        if args.route_library is not None:
            route_library = args.route_library.resolve(strict=True)
            report["route_library"] = str(route_library)
            torch.ops.load_library(str(route_library))
        if args.exact_library is not None:
            if args.phase != "service":
                parser.error("--exact-library requires --phase service")
            torch.ops.load_library(str(args.exact_library.resolve(strict=True)))
            run_service(device, args.repeats, report, mixed=True)
        else:
            probe = {"quant": run, "moe": run_moe, "service": run_service}[args.phase]
            probe(device, args.repeats, report)
        report["status"] = "PASSED"
    except Exception:
        report.update(status="FAILED", traceback=traceback.format_exc())
        raise
    finally:
        args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
