# SPDX-License-Identifier: Apache-2.0
"""Compare native 310P SplitFuse mask and page formats on target prefill shapes."""

import argparse
import json
import math
import traceback
from copy import copy
from functools import partial
from itertools import accumulate
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch_npu
from vllm.forward_context import override_forward_context

from experimental.gmm_310p_ascendc.bench_decode_graph import capture_graphs, graph_p50
from experimental.gmm_310p_ascendc.bench_moe_chain import measure
from vllm_ascend._310p.attention import attention_v1
from vllm_ascend._310p.attention.attention_mask import AttentionMaskBuilder310, is_compressed_mask_supported
from vllm_ascend._310p.attention.attention_v1 import MASK_TYPE_NORM_COMPRESS_PAGED_ATTENTION
from vllm_ascend._310p.attention.metadata_builder import set_query_lens_cpu
from vllm_ascend._310p.attention.splitfuse_prefill import make_query_schedule
from vllm_ascend.utils import ACL_FORMAT_FRACTAL_NZ

QUERY_HEADS = 8
HEAD_DIM = 256
CASES = {
    "verify_b64_k5": ((6,) * 64, tuple(3504 + (i * 53) % 401 for i in range(64))),
    "boundary": ((17, 33, 8), (1553, 1569, 1733)),
    "prefix8192": ((2064, 2064, 2064, 2000), (3600, 3600, 3600, 3536)),
    "ragged8192": ((2496, 1952, 1312, 992, 768, 672), (4032, 3488, 2848, 2528, 2304, 2208)),
    "offset4096": ((1552, 1256, 1288), (3163, 3453, 3035)),
    "prefix4096": ((1552, 1256, 1288), (3088, 2792, 2824)),
    "offset_aligned_q4096": ((1552, 1264, 1280), (3163, 3461, 3027)),
    "prefix6144": ((1536, 1472, 1536, 1600), (3072, 3008, 3072, 3136)),
    "odd8192": ((2049, 2055, 2061, 2027), (3585, 3591, 3597, 3563)),
    "mixed8192": (
        (2064, 2000, 2048, 2048, 8, 8, 8, 8),
        (3600, 3536, 3584, 3584, 3601, 3701, 3801, 3901),
    ),
    "mixed52_8192": (
        (2016, 1952, 1912, 1928) + (8,) * 48,
        (3552, 3488, 3448, 3464) + tuple(3500 + i for i in range(48)),
    ),
}


# Continuous admission: 60 ongoing K5 verifies precede four chunked prefills.
# Some decode rows read valid KV pages above column 63.
for _name, _tail, _extra_prefix in (
    ("mixed64_k5_7600", 1048, 0),
    ("mixed64_k5_8192", 1640, 0),
    ("mixed64_k5_7600_unaligned", 1048, 1),
):
    CASES[_name] = (
        (6,) * 60 + (2064, 2064, 2064, _tail),
        tuple(3606 + (47 * row) % 580 for row in range(60))
        + (3600, 3600, 3600, 1536 + _tail + _extra_prefix),
    )


def pack_cache(tensor, device):
    pages, page_size, dim = tensor.shape
    layout = tensor.view(pages, page_size, dim // 16, 16).permute(0, 2, 1, 3).contiguous()
    return torch_npu.npu_format_cast(layout.to(device), ACL_FORMAT_FRACTAL_NZ)


def make_case(query_lengths, context_lengths, page, max_len, device, *, shared_prefix=1536):
    generator = torch.Generator().manual_seed(310)
    prefix = shared_prefix
    starts = [0, *accumulate(query_lengths)]
    query_cpu = (torch.randn(starts[-1], QUERY_HEADS, HEAD_DIM, generator=generator) * 0.5).half()

    def random_kv(rows):
        return (torch.randn(rows, HEAD_DIM, generator=generator) * 0.5).half()

    shared_kv = [random_kv(prefix) for _ in range(2)]
    logical_kv = [
        [torch.cat((shared, random_kv(length - prefix))) for shared in shared_kv] for length in context_lengths
    ]
    private_counts = [math.ceil((length - prefix) / page) for length in context_lengths]
    page_count = 1 + prefix // page + sum(private_counts)
    page_order = iter((torch.randperm(page_count - 1, generator=generator) + 1).tolist())
    cache = [torch.full((page_count, page, HEAD_DIM), 4.0, dtype=torch.float16) for _ in range(2)]
    table = torch.zeros((len(context_lengths), math.ceil(max_len / page)), dtype=torch.int32)
    shared_pages = [next(page_order) for _ in range(prefix // page)]
    for physical, start in zip(shared_pages, range(0, prefix, page), strict=True):
        for dst, src in zip(cache, shared_kv, strict=True):
            dst[physical] = src[start : start + page]
    for row, length in enumerate(context_lengths):
        private_pages = [next(page_order) for _ in range(private_counts[row])]
        pages = shared_pages + private_pages
        table[row, : len(pages)] = torch.tensor(pages, dtype=torch.int32)
        for physical, start in zip(private_pages, range(prefix, length, page), strict=True):
            for dst, src in zip(cache, logical_kv[row], strict=True):
                values = src[start : start + page]
                dst[physical, : values.shape[0]] = values
    return query_cpu, [pack_cache(tensor, device) for tensor in cache], table.to(device), starts, logical_kv


def check_output(actual, query, starts, context_lengths, logical_kv, scale):
    max_abs = 0.0
    for row, (start, end) in enumerate(zip(starts[:-1], starts[1:], strict=True)):
        length = context_lengths[row]
        # Check deterministic positions across the request, including its first and last.
        indices = torch.linspace(0, end - start - 1, min(64, end - start), dtype=torch.int64)
        q = query[start + indices].float()
        keys, values = (tensor.float() for tensor in logical_kv[row])
        q_pos = indices + length - (end - start)
        logits = torch.einsum("qhd,kd->hqk", q, keys) * scale
        probs = logits.masked_fill(torch.arange(length) > q_pos[:, None], float("-inf")).softmax(-1)
        expected = torch.einsum("hqk,kd->qhd", probs, values).half()
        observed = actual[start + indices]
        torch.testing.assert_close(observed, expected, rtol=0.01, atol=0.002)
        max_abs = max(max_abs, (observed - expected).abs().max().item())
    return max_abs


@torch.inference_mode()
def run(args, report):
    device = torch.device(f"npu:{args.device}")
    torch.set_num_threads(1)
    torch.npu.set_device(device)
    torch.npu.set_compile_mode(jit_compile=False)
    compressed = is_compressed_mask_supported()
    report.update(
        device_name=torch.npu.get_device_name(device), torch=torch.__version__, torch_npu=torch_npu.__version__
    )
    report["compressed_available"] = compressed
    if args.mask == "compressed" and not compressed:
        report["status"] = "UNAVAILABLE"
        return

    AttentionMaskBuilder310(device, args.max_len)
    scale = HEAD_DIM**-0.5
    for name in args.cases:
        lengths, contexts = CASES[name]
        print(f"{name} {args.mask} page={args.page}", flush=True)
        query_cpu, (keys, values), table, starts, logical_kv = make_case(
            lengths, contexts, args.page, args.max_len, device
        )
        query = query_cpu.to(device)
        output = torch.full_like(query, float("nan"))
        seq_lens = torch.tensor(contexts, dtype=torch.int32, device=device)
        query_lens = torch.tensor(lengths, dtype=torch.int32)
        if args.mask == "compressed":
            op = torch_npu._npu_paged_attention_splitfuse_v2
            prepare_mask = partial(AttentionMaskBuilder310.get_compressed_splitfuse_mask, device)
            options = {"mask_type": MASK_TYPE_NORM_COMPRESS_PAGED_ATTENTION}
        else:
            op = torch_npu._npu_paged_attention_splitfuse
            metadata = SimpleNamespace(
                query_start_loc=torch.tensor(starts, dtype=torch.int32, device=device), seq_lens=seq_lens
            )
            prepare_mask = partial(AttentionMaskBuilder310.get_splitfuse_mask, metadata, device)
            options = {}
        mask = prepare_mask()
        attention = partial(
            op,
            query=query,
            key_cache=keys,
            value_cache=values,
            mask=mask,
            num_kv_heads=1,
            num_heads=QUERY_HEADS,
            scale_value=scale,
            out=output,
            **options,
        )

        native = partial(attention, block_table=table, seq_len=query_lens, context_lens=seq_lens)
        native()
        actual = output.cpu()
        if not bool(torch.isfinite(actual).all()):
            raise AssertionError("SplitFuse left nonfinite values in its output")
        reference_error = None
        max_abs = None
        try:
            max_abs = check_output(actual, query_cpu, starts, contexts, logical_kv, scale)
        except AssertionError as error:
            if not args.diagnose_reference:
                raise
            reference_error = str(error)
        del logical_kv, query_cpu
        case = {
            "case": name,
            "query_lens": lengths,
            "context_lens": contexts,
            "page": args.page,
            "table_shape": list(table.shape),
            "mask_shape": list(mask.shape),
            "mask_format": torch_npu.get_npu_format(mask),
            "mask_bytes": mask.numel() * mask.element_size(),
            "max_sample_abs_error": max_abs,
            **measure(native, args.warmup, args.repeats),
        }
        if args.measure_mask_build:
            case["mask_build"] = measure(prepare_mask, args.warmup, args.repeats)
        if reference_error is not None:
            case["reference_error"] = reference_error
        if args.split_query:
            case["splits"] = []
            for chunk in args.split_query:
                split = measure_split(chunk, query_lens, seq_lens, table, attention, output, actual, args)
                case["splits"].append(split)
                print(json.dumps({"case": name, **split}), flush=True)
        if args.dispatch:
            case["dispatch"] = measure_dispatch(query, keys, values, query_lens, seq_lens, table, output, actual, args)
        if args.split_batch:
            case["batch_split_graph"] = measure_batch_split(
                args, starts, query_lens, seq_lens, table, attention, query, output, actual
            )
        report["cases"].append(case)
        print(json.dumps(case), flush=True)
    report["status"] = "FAILED" if any("reference_error" in case for case in report["cases"]) else "PASSED"


def measure_batch_split(args, starts, query_lens, seq_lens, table, attention, query, output, reference):
    """Measure graph launches after splitting independent requests, with metadata reused."""
    rows = query_lens.numel()

    def make_forward(group_size):
        calls = []
        for first in range(0, rows, group_size):
            stop = min(first + group_size, rows)
            q_slice = slice(starts[first], starts[stop])
            calls.append(partial(
                attention,
                query=query[q_slice], out=output[q_slice], block_table=table[first:stop],
                seq_len=query_lens[first:stop], context_lens=seq_lens[first:stop],
            ))

        def forward():
            for call in calls:
                call()
            return output

        return forward

    variants = {"native": make_forward(rows)}
    variants.update({f"batch{size}": make_forward(size) for size in args.split_batch if size < rows})
    graphs = capture_graphs(variants)
    report = {name: {} for name in graphs}
    for case in ("captured_inputs", "updated_inputs"):
        if case == "updated_inputs":
            seq_lens.copy_(seq_lens.flip(0))
            table.copy_(table.flip(0))
            variants["native"]()
            reference = output.cpu()
        for name, (graph, written) in graphs.items():
            written.fill_(float("nan"))
            graph.replay()
            observed = written.cpu()
            torch.testing.assert_close(observed, reference, rtol=0.01, atol=0.002)
            report[name][case] = {
                "max_abs": float((observed - reference).abs().max()),
                "bitwise": torch.equal(observed, reference),
            }
    for name, latency in graph_p50(graphs, args.repeats).items():
        report[name]["event_p50_ms"] = latency
    return report


def measure_split(chunk, query_lens, seq_lens, table, attention, output, reference, args):
    def prepare():
        return make_query_schedule(query_lens.tolist(), seq_lens, table, chunk)

    q, c, pages = prepare()
    split_attention = partial(attention, block_table=pages, seq_len=q, context_lens=c)
    output.fill_(float("nan"))
    split_attention()
    observed = output.cpu()
    torch.testing.assert_close(observed, reference, rtol=0.01, atol=0.002)
    return {
        "chunk": chunk,
        "segments": q.numel(),
        "exact_mismatches": (observed.view(torch.int16) != reference.view(torch.int16)).count_nonzero().item(),
        "max_abs_vs_unsplit": (observed - reference).abs().max().item(),
        "metadata_build": measure(prepare, args.warmup, args.repeats),
        **measure(split_attention, args.warmup, args.repeats),
    }


def measure_target_attention_layers(impl, metadata, query, context, config, args):
    """Time ten target attention calls with distinct KV stores and fresh per-forward schedules."""
    groups = []
    forwards = []
    outputs = []
    for _ in range(args.dispatch_groups):
        group = copy(metadata)
        group.block_tables = metadata.block_tables.clone()
        groups.append(group)
    for layer in range(10):
        backend = copy(impl)
        # Distinct layer storage. Alternating K and V also exercises different outputs.
        keys, values = (impl.key_cache, impl.value_cache) if layer % 2 == 0 else (impl.value_cache, impl.key_cache)
        backend.key_cache = torch_npu.npu_format_cast(keys.clone(), ACL_FORMAT_FRACTAL_NZ)
        backend.value_cache = torch_npu.npu_format_cast(values.clone(), ACL_FORMAT_FRACTAL_NZ)
        group = groups[layer % len(groups)]
        out = torch.empty_like(query)
        outputs.append(out)
        forwards.append(partial(backend.forward_chunked_prefill_310, query, group, out))

    context.attn_metadata = {f"target_{i}": groups[i % len(groups)] for i in range(len(forwards))}

    def forward():
        context.splitfuse_prefill_schedules.clear()
        for attend in forwards:
            attend()

    config.prefill_splitfuse_query_split = False
    forward()
    expected = [out.clone() for out in outputs]
    native = measure(forward, args.warmup, args.repeats)
    config.prefill_splitfuse_query_split = True
    for out in outputs:
        out.fill_(float("nan"))
    forward()
    if len(context.splitfuse_prefill_schedules) != len(groups):
        raise AssertionError("Expected one schedule per KV group per forward")
    for layer, (observed, baseline) in enumerate(zip(outputs, expected, strict=True)):
        if not torch.equal(observed.cpu().view(torch.int16), baseline.cpu().view(torch.int16)):
            raise AssertionError(f"Target attention layer {layer} differs from its native FP16 output")
    segmented = measure(forward, args.warmup, args.repeats)
    return {"layers": len(forwards), "kv_groups": len(groups), "native": native, "segmented": segmented, "exact": True}


def measure_dispatch(query, keys, values, query_lens, seq_lens, table, output, reference, args):
    impl = object.__new__(attention_v1.AscendAttentionBackendImpl310)
    impl.support_compressed_mask = True
    impl.head_size, impl.num_heads, impl.num_kv_heads = HEAD_DIM, QUERY_HEADS, 1
    impl.sliding_window = impl.sinks = None
    impl.scale = HEAD_DIM**-0.5
    impl.key_cache, impl.value_cache = keys, values
    context_lengths = seq_lens.cpu().tolist()
    metadata = attention_v1.AscendMetadata(
        attn_state=attention_v1.AscendAttentionState.ChunkedPrefill,
        num_actual_tokens=query.shape[0],
        num_prefills=(query_lens > 8).count_nonzero().item(),
        seq_lens=seq_lens,
        seq_lens_list=context_lengths,
        block_tables=table,
        causal=True,
    )
    set_query_lens_cpu(metadata, query_lens)
    context = SimpleNamespace(attn_metadata={"target": metadata}, is_draft_model=False)
    forward = partial(impl.forward_chunked_prefill_310, query, metadata, output)
    config = SimpleNamespace(prefill_splitfuse_query_split=False)
    with override_forward_context(context), patch.object(attention_v1, "get_ascend_config", return_value=config):
        native = measure(forward, args.warmup, args.repeats)
        config.prefill_splitfuse_query_split = True
        output.fill_(float("nan"))
        forward()
        schedule = getattr(context, "splitfuse_prefill_schedules", {}).get(id(metadata))
        expected_fallback = any(
            length > 64 and (context_length - length) % 64
            for length, context_length in zip(query_lens.tolist(), context_lengths, strict=True)
        )
        torch.testing.assert_close(output.cpu(), reference, rtol=0, atol=0)
        if expected_fallback:
            if schedule is not None:
                raise AssertionError("An unaligned prefix entered the split route")
            return {"fallback": "unaligned_prefix", "native": native, "exact": True}
        if schedule is None:
            raise AssertionError("Expected a split schedule for the dispatch probe")
        if metadata.block_tables is not table or metadata.seq_lens is not seq_lens:
            raise AssertionError("SplitFuse replaced metadata shared with KV writes")
        warm = measure(forward, args.warmup, args.repeats)

        def cold_forward():
            context.splitfuse_prefill_schedules.clear()
            return forward()

        cold = measure(cold_forward, args.warmup, args.repeats)
        context.is_draft_model = True
        context.splitfuse_prefill_schedules.clear()
        forward()
        if context.splitfuse_prefill_schedules:
            raise AssertionError("Draft forward built a target split schedule")
        torch.testing.assert_close(output.cpu(), reference, rtol=0, atol=0)
        context.is_draft_model = False
        with patch.object(torch.npu, "is_current_stream_capturing", return_value=True):
            forward()
        if context.splitfuse_prefill_schedules:
            raise AssertionError("Capture forward built an eager split schedule")
        torch.testing.assert_close(output.cpu(), reference, rtol=0, atol=0)
        result = {"segments": schedule.query_lens.numel(), "native": native, "warm": warm, "cold": cold, "exact": True}
        if args.dispatch_groups:
            result["ten_target_layers"] = measure_target_attention_layers(impl, metadata, query, context, config, args)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--page", type=int, choices=(64, 128), default=64)
    parser.add_argument("--mask", choices=("explicit", "compressed"), required=True)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=("boundary", "prefix8192", "mixed8192"))
    parser.add_argument("--max-len", type=int, default=4096)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=25)
    parser.add_argument("--measure-mask-build", action="store_true", help="Also time the production mask builder")
    parser.add_argument("--split-query", nargs="+", type=int, choices=(64, 128, 256, 512, 1024))
    parser.add_argument("--split-batch", nargs="+", type=int, choices=(8, 16, 32))
    parser.add_argument("--dispatch", action="store_true", help="Exercise the opt-in 64-token runtime route")
    parser.add_argument(
        "--dispatch-groups", type=int, choices=(1, 2, 5, 10),
        help="Also time ten target attention layers sharing this many KV metadata groups",
    )
    parser.add_argument("--diagnose-reference", action="store_true", help="Report both accuracy comparisons on failure")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.dispatch_groups and not args.dispatch:
        parser.error("--dispatch-groups requires --dispatch")
    needs_context = max(max(CASES[name][1]) for name in args.cases)
    if args.max_len < needs_context or args.max_len % args.page or args.warmup < 0 or args.repeats < 1:
        parser.error("require an aligned max length covering every context, nonnegative warmup and positive repeats")
    if (args.split_query or args.split_batch or args.dispatch) and args.mask != "compressed":
        parser.error("the split experiments use the compressed mask")
    if args.dispatch and (args.page != 64 or "boundary" in args.cases):
        parser.error("the dispatch probe requires page 64 and large-prefill cases")
    report = {"mask": args.mask, "warmup": args.warmup, "repeats": args.repeats, "cases": []}
    try:
        run(args, report)
    except Exception:
        report.update(status="FAILED", traceback=traceback.format_exc())
        raise
    finally:
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    if report["status"] == "FAILED":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
