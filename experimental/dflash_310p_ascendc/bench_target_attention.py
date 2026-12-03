# SPDX-License-Identifier: Apache-2.0
"""Compare native 310P SplitFuse mask and page formats on target prefill shapes."""

import argparse
import json
import math
import traceback
from functools import partial
from itertools import accumulate
from pathlib import Path
from types import SimpleNamespace

import torch
import torch_npu

from experimental.gmm_310p_ascendc.bench_moe_chain import measure
from vllm_ascend._310p.attention.attention_mask import AttentionMaskBuilder310, is_compressed_mask_supported
from vllm_ascend._310p.attention.attention_v1 import MASK_TYPE_NORM_COMPRESS_PAGED_ATTENTION
from vllm_ascend.utils import ACL_FORMAT_FRACTAL_NZ

QUERY_HEADS = 8
HEAD_DIM = 256
CASES = {
    "boundary": ((17, 33, 8), (1553, 1569, 1733)),
    "prefix8192": ((2064, 2064, 2064, 2000), (3600, 3600, 3600, 3536)),
    "mixed8192": (
        (2064, 2000, 2048, 2048, 8, 8, 8, 8),
        (3600, 3536, 3584, 3584, 3601, 3701, 3801, 3901),
    ),
}


def pack_cache(tensor, device):
    pages, page_size, dim = tensor.shape
    layout = tensor.view(pages, page_size, dim // 16, 16).permute(0, 2, 1, 3).contiguous()
    return torch_npu.npu_format_cast(layout.to(device), ACL_FORMAT_FRACTAL_NZ)


def make_case(query_lengths, context_lengths, page, max_len, device):
    generator = torch.Generator().manual_seed(310)
    prefix = 1536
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

        forward = partial(
            op,
            query=query,
            key_cache=keys,
            value_cache=values,
            mask=mask,
            block_table=table,
            seq_len=query_lens,
            context_lens=seq_lens,
            num_kv_heads=1,
            num_heads=QUERY_HEADS,
            scale_value=scale,
            out=output,
            **options,
        )

        forward()
        actual = output.cpu()
        if not bool(torch.isfinite(actual).all()):
            raise AssertionError("SplitFuse left nonfinite values in its output")
        max_abs = check_output(actual, query_cpu, starts, contexts, logical_kv, scale)
        del actual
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
            **measure(forward, args.warmup, args.repeats),
        }
        if args.measure_mask_build:
            case["mask_build"] = measure(prepare_mask, args.warmup, args.repeats)
        report["cases"].append(case)
        print(json.dumps(case), flush=True)
    report["status"] = "PASSED"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--page", type=int, choices=(64, 128), default=64)
    parser.add_argument("--mask", choices=("explicit", "compressed"), required=True)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    parser.add_argument("--max-len", type=int, default=4096)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=25)
    parser.add_argument("--measure-mask-build", action="store_true", help="Also time the production mask builder")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    needs_context = max(max(CASES[name][1]) for name in args.cases)
    if args.max_len < needs_context or args.max_len % args.page or args.warmup < 0 or args.repeats < 1:
        parser.error("require an aligned max length covering every context, nonnegative warmup and positive repeats")
    report = {"mask": args.mask, "warmup": args.warmup, "repeats": args.repeats, "cases": []}
    try:
        run(args, report)
    except Exception:
        report.update(status="FAILED", traceback=traceback.format_exc())
        raise
    finally:
        args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
