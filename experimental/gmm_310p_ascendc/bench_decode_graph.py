# SPDX-License-Identifier: Apache-2.0
"""Compare native and prefill-style W8A8 MoE inside fixed decode ACLGraphs."""

import argparse
import json
import statistics
from pathlib import Path

import torch
import torch_npu

from experimental.gmm_310p_ascendc.bench_moe_chain import make_weights
from experimental.gmm_310p_ascendc.smoke import native, route
from vllm_ascend._310p.ops.prefill_gmm import EXPERTS, TOP_K, prefill_gmm_ops


def paired_graph_p50(callbacks, repeats):
    return graph_p50(capture_graphs(callbacks), repeats)


def capture_graphs(callbacks):
    graphs = {}
    for name, fn in callbacks.items():
        for _ in range(4):
            fn()
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            output = fn()
        graphs[name] = (graph, output)
    return graphs


def graph_p50(graphs, repeats):
    begin, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
    samples = {name: [] for name in graphs}
    for iteration in range(repeats):
        order = graphs if iteration % 2 == 0 else reversed(graphs)
        for name in order:
            begin.record()
            graphs[name][0].replay()
            end.record()
            end.synchronize()
            samples[name].append(begin.elapsed_time(end))
    return {name: statistics.median(values) for name, values in samples.items()}


def set_router_inputs(inputs, logits, seed, layout):
    generator = torch.Generator().manual_seed(3200 + seed)
    inputs.copy_(torch.randn(inputs.shape, dtype=torch.float16, generator=generator) * 0.125)
    scores = torch.randn(logits.shape, generator=generator)
    if layout == "skewed":
        scores[:, :104] += 8
    elif layout == "boundary":
        # Include exact ties and neighbors one FP16 ULP apart near rank 8.
        scores[::4, :9] = 8
        scores[::8, 0] = 8.0078125
        scores[1::4, :] *= 0.002
    logits.copy_(scores.to(torch.float16))


def router_forward(inputs, logits, weights, router, custom_down):
    w1, w2 = weights
    if router == "native":
        probabilities, ids, _ = torch_npu.npu_moe_gating_top_k_softmax(logits, k=TOP_K)
        probabilities = probabilities / probabilities.sum(dim=-1, keepdim=True)
    else:
        probabilities, ids = logits.softmax(dim=-1).topk(TOP_K, dim=-1)
        probabilities = probabilities / probabilities.sum(dim=-1, keepdim=True)
    ids = ids.to(torch.int32)
    dispatched, reverse, groups = route(inputs, ids)
    groups = groups.long()
    activated = torch_npu.npu_swiglu(native(dispatched, *w1, groups))
    down = (prefill_gmm_ops().gmm2 if custom_down else native)(activated, *w2, groups)
    output = torch_npu.npu_moe_token_unpermute(down, reverse.abs(), probs=probabilities)
    return output, ids, probabilities


def bench_router_chain(rows, device, weights, repeats):
    """Compare both router and down-projection switches on the same activations."""
    inputs = torch.empty(rows, 2048, dtype=torch.float16, device=device)
    logits = torch.empty(rows, EXPERTS, dtype=torch.float16, device=device)

    def forward(router, custom_down):
        return router_forward(inputs, logits, weights, router, custom_down)

    variants = {
        "native": ("native", False), "gmm2": ("native", True),
        "fp16_softmax_first": ("fp16", False),
        "fp16_softmax_first_gmm2": ("fp16", True),
    }
    set_router_inputs(inputs, logits, 0, "balanced")
    graphs = capture_graphs({name: lambda pair=pair: forward(*pair) for name, pair in variants.items()})
    report = {"target_rows": rows, "expanded_rows": rows * TOP_K, "layouts": {}}
    for seed, layout in enumerate(("balanced", "skewed", "boundary"), start=1):
        set_router_inputs(inputs, logits, seed, layout)
        baseline, baseline_ids, baseline_probabilities = (tensor.cpu() for tensor in forward("native", False))
        counts = torch.bincount(baseline_ids.flatten().long(), minlength=EXPERTS)
        baseline_sorted, baseline_order = baseline_ids.sort(dim=-1)
        baseline_weights = baseline_probabilities.gather(-1, baseline_order).float()
        errors = {}
        for name, (graph, outputs) in graphs.items():
            graph.replay()
            actual, ids, probabilities = (tensor.cpu() for tensor in outputs)
            eager = forward(*variants[name])
            for replay, direct in zip((actual, ids, probabilities), eager, strict=True):
                torch.testing.assert_close(replay, direct.cpu(), rtol=0, atol=0)
            sorted_ids, order = ids.sort(dim=-1)
            equal_experts = (sorted_ids == baseline_sorted).all(dim=-1)
            delta = actual.float() - baseline.float()
            weights = probabilities.gather(-1, order).float()
            errors[name] = {
                "expert_set_differences": int((~equal_experts).sum()),
                "expert_order_differences": int((ids != baseline_ids).any(dim=-1).sum()),
                "matching_set_weight_max_abs": float((weights - baseline_weights)[equal_experts].abs().max())
                if equal_experts.any() else None,
                "output_max_abs": float(delta.abs().max()),
                "output_rel_l2": float(delta.norm() / baseline.float().norm().clamp_min(1e-12)),
                "output_bitwise_native": torch.equal(actual, baseline),
            }
        measured = graph_p50(graphs, repeats)
        report["layouts"][layout] = {
            "active_experts": int(counts.count_nonzero()), "max_rows_per_expert": int(counts.max()),
            "variants": {name: {"graph_event_p50_ms": measured[name], **errors[name]} for name in graphs},
        }
        print(f"decode MoE router {rows} rows {layout}: {measured}", flush=True)
    return report


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--rows", type=int, nargs="+", default=[384, 448])
    parser.add_argument("--repeats", type=int, default=25)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.repeats < 1 or any(not 128 <= n <= 1024 for n in args.rows):
        parser.error("Expected 128–1024 source rows and positive repeats")
    library = args.library.resolve(strict=True)
    torch.set_num_threads(1)
    torch.manual_seed(310)
    device = torch.device(f"npu:{args.device}")
    torch.npu.set_device(device)
    torch.npu.set_compile_mode(jit_compile=False)
    torch.ops.load_library(str(library))
    weights = (make_weights(512, 2048, device), make_weights(2048, 256, device))
    cases = [bench_router_chain(rows, device, weights, args.repeats) for rows in args.rows]
    report = {"device": torch.npu.get_device_name(device), "torch": torch.__version__,
              "torch_npu": torch_npu.__version__, "library": str(library), "repeats": args.repeats, "cases": cases}
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
