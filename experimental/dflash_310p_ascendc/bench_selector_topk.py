# SPDX-License-Identifier: Apache-2.0
"""Measure the DFlash2 full-vocabulary local candidate TopK after logits GEMM."""

import argparse
import json
from pathlib import Path

import torch
import torch_npu

from experimental.gmm_310p_ascendc.bench_decode_graph import capture_graphs, graph_p50, paired_graph_p50
from vllm_ascend._310p.dflash_handoff import screened_local_topk


def bench_router(rows, device, repeats):
    logits = torch.randn(rows, 256, dtype=torch.float16, device=device)

    def native():
        weights, ids, _ = torch_npu.npu_moe_gating_top_k_softmax(logits, k=8)
        return weights / weights.sum(dim=-1, keepdim=True), ids.to(torch.int32)

    def selected_softmax():
        scores, ids = logits.topk(8, dim=-1)
        return scores.float().softmax(dim=-1).to(logits.dtype), ids.to(torch.int32)

    def compare():
        def order_by_id(output):
            weights, ids = (t.cpu() for t in output)
            ids, order = ids.sort(dim=-1)
            return weights.gather(-1, order).float(), ids

        expected_weights, expected_ids = order_by_id(native())
        weights, ids = order_by_id(selected_softmax())
        matching = (ids == expected_ids).all(dim=-1)
        return {
            "different_expert_set_rows": int((~matching).sum()),
            "matching_rows_weights_max_abs": float((weights[matching] - expected_weights[matching]).abs().max())
            if matching.any() else None,
        }

    complete = compare()
    p50 = paired_graph_p50({"native_renormalize": native, "selected_softmax": selected_softmax}, repeats)
    # Check tokens whose selected set can change when softmax rounds close logits.
    logits[::2, :9] = 9.0
    logits[::4, 0] = 9.0078125
    return {"input_shape": list(logits.shape), "random": complete, "tied_boundary": compare(), "p50_ms": p50}


def bench_chunk_screen(logits, top_k, chunk_sizes, repeats):
    vocab = logits.shape[1]
    callbacks = {"native": lambda: logits.topk(top_k, dim=-1)}
    for size in chunk_sizes:
        if vocab % size or vocab // size < top_k:
            continue
        callbacks[f"chunk{size}"] = lambda size=size: screened_local_topk(logits, top_k, size)
    graphs = capture_graphs(callbacks)

    def check(row_slice=slice(None)):
        expected_values, expected_ids = (tensor.cpu() for tensor in callbacks["native"]())
        expected_set = expected_ids.sort(dim=-1).values
        matched = {}
        for name, (graph, outputs) in graphs.items():
            graph.replay()
            values, ids = (tensor.cpu() for tensor in outputs)
            eager_values, eager_ids = (tensor.cpu() for tensor in callbacks[name]())
            torch.testing.assert_close(values, eager_values, rtol=0, atol=0, equal_nan=True)
            torch.testing.assert_close(ids, eager_ids, rtol=0, atol=0)
            value_diff = (~torch.isclose(values, expected_values, atol=0, rtol=0, equal_nan=True)).any(dim=-1)
            id_diff = (ids != expected_ids).any(dim=-1)
            set_diff = (ids.sort(dim=-1).values != expected_set).any(dim=-1)
            matched[name] = {
                "different_value_rows": int(value_diff[row_slice].sum()),
                "different_id_rows": int(id_diff[row_slice].sum()),
                "different_set_rows": int(set_diff[row_slice].sum()),
            }
            different = torch.where((value_diff | id_diff)[row_slice])[0]
            if different.numel():
                index = torch.arange(ids.shape[0])[row_slice][different[0]]
                matched[name]["first_difference"] = {
                    "row": int(index),
                    "native_ids": expected_ids[index].tolist(),
                    "ids": ids[index].tolist(),
                    "native_fp16_bits": expected_values[index].view(torch.int16).tolist(),
                    "fp16_bits": values[index].view(torch.int16).tolist(),
                }
        return matched

    samples = {"random": check()}
    timings = graph_p50(graphs, repeats)

    # Equal winners in a single region and equal group maxima across the
    # vocabulary exercise distinct selection boundaries.
    logits.fill_(-4)
    logits[:, : top_k + 7].fill_(4)
    samples["in_block_ties"] = check()
    logits.fill_(-4)
    logits[:, :: max(chunk_sizes)].fill_(4)
    samples["cross_block_ties"] = check()
    logits.fill_(-4)
    samples["all_equal"] = check()
    logits.fill_(-torch.inf)
    logits[::4, -top_k - 2 :].fill_(torch.inf)
    logits[1::4, :: max(chunk_sizes)].fill_(torch.nan)
    logits[2::4, -top_k - 2 :].fill_(-0.0)
    logits[2::4, :: max(chunk_sizes)].fill_(0.0)
    for start, name in enumerate(("positive_inf", "nan", "signed_zero", "negative_inf")):
        samples[name] = check(slice(start, None, 4))
    logits.fill_(-torch.inf)
    logits[::2, -top_k * 2 :: 3].fill_(-65504)
    logits[1::2, -top_k * 2 :: 5].fill_(1)
    samples["sparse_finite"] = check()
    return {"top_k": top_k, "graph_event_p50_ms": timings, "dynamic_accuracy": samples}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--shard-vocab", type=int, default=124160)
    parser.add_argument("--selector-top-k", type=int, nargs="+", default=[8, 16])
    parser.add_argument("--repeats", type=int, default=25)
    parser.add_argument("--native-only", action="store_true", help="Isolate native local TopK for profiler capture")
    parser.add_argument("--router-only", action="store_true", help="Use target MoE TopK shape instead of draft vocab")
    parser.add_argument("--chunk-screen", type=int, nargs="+", help="Try block-maximum screening at these chunk widths")
    parser.add_argument("--screen-profile", type=int, help="Capture only the selected chunk width for msprof")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if min(args.batch, args.k, args.shard_vocab, args.repeats, *args.selector_top_k) < 1:
        parser.error("Shapes and repeats must be positive")
    parts = [] if args.native_only else [n for n in (2, 4, 8) if args.shard_vocab % n == 0]
    if max(args.selector_top_k) > args.shard_vocab // max(parts, default=1):
        parser.error("Selector TopK cannot exceed the local vocabulary partition")

    device = torch.device(f"npu:{args.device}")
    torch.set_num_threads(1)
    torch.npu.set_device(device)
    torch.npu.set_compile_mode(jit_compile=False)
    torch.manual_seed(310)
    if args.router_only:
        report = bench_router(args.batch * (args.k + 1), device, args.repeats)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report), flush=True)
        return
    rows = args.batch * args.k
    logits = torch.randn(rows, args.shard_vocab, dtype=torch.float16, device=device)
    if args.screen_profile:
        size = args.screen_profile
        if size < 1 or args.shard_vocab % size or max(args.selector_top_k) > args.shard_vocab // size:
            parser.error("Profile chunk width must divide the vocabulary and leave at least top-k chunks")
        timings = {
            top_k: paired_graph_p50({"screened": lambda: screened_local_topk(logits, top_k, size)}, args.repeats)
            for top_k in args.selector_top_k
        }
        report = {"logits_shape": list(logits.shape), "chunk_size": size, "graph_event_p50_ms": timings}
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report), flush=True)
        return
    offsets = {n: torch.arange(n, dtype=torch.int64, device=device) * (args.shard_vocab // n) for n in parts}
    if args.chunk_screen:
        if min(args.chunk_screen) < 1:
            parser.error("Chunk widths must be positive")
        cases = []
        for top_k in args.selector_top_k:
            logits.normal_()
            cases.append(bench_chunk_screen(logits, top_k, args.chunk_screen, args.repeats))
        inf_probe = torch.tensor([-torch.inf, -65504, -1, torch.inf], dtype=torch.float16).to(device)
        report = {"device": torch.npu.get_device_name(device), "torch_npu": torch_npu.__version__,
                  "logits_shape": list(logits.shape), "cases": cases,
                  "negative_inf_probe": {
                      "input_fp16_bits": inf_probe.view(torch.int16).cpu().tolist(),
                      "scalar_eq": (inf_probe == -torch.inf).cpu().tolist(),
                      "bit_eq": (inf_probe.view(torch.int16) == -0x400).cpu().tolist(),
                  }}
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report), flush=True)
        return

    def select_segments(top_k, n):
        values, ids = logits.view(rows * n, -1).topk(top_k, dim=-1)
        ids = (ids.view(rows, n, top_k) + offsets[n][None, :, None]).flatten(1)
        winners, selected = values.view(rows, n * top_k).topk(top_k, dim=-1)
        return winners, ids.gather(1, selected)

    cases = []
    for top_k in args.selector_top_k:
        def native():
            return logits.topk(top_k, dim=-1)

        expected_values, expected_ids = (t.cpu() for t in native())
        callbacks = {"native_local_topk": native}
        matching_ids = {}
        if not args.native_only:
            def unsorted_then_sort():
                values, ids = logits.topk(top_k, dim=-1, sorted=False)
                ordered, order = values.sort(dim=-1, descending=True, stable=True)
                return ordered, ids.gather(1, order)

            callbacks["unsorted_then_sort"] = unsorted_then_sort
            values, ids = (t.cpu() for t in unsorted_then_sort())
            torch.testing.assert_close(values, expected_values, rtol=0, atol=0)
            matching_ids["unsorted_then_sort"] = int((ids != expected_ids).any(dim=1).sum())
        for n in parts:
            name = f"split{n}"
            callbacks[name] = lambda n=n: select_segments(top_k, n)
            values, ids = (t.cpu() for t in callbacks[name]())
            torch.testing.assert_close(values, expected_values, rtol=0, atol=0)
            matching_ids[name] = int((ids != expected_ids).any(dim=1).sum())
        cases.append({"top_k": top_k, "different_id_rows": matching_ids,
                      "graph_event_p50_ms": paired_graph_p50(callbacks, args.repeats)})
    report = {"device": torch.npu.get_device_name(device), "torch_npu": torch_npu.__version__,
              "logits_shape": list(logits.shape), "cases": cases}
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
