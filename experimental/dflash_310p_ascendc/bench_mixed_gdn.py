# SPDX-License-Identifier: Apache-2.0
"""Measure the actual 310P mixed GDN core with synthetic DFlash requests."""

import argparse
import hashlib
import json
import statistics
import time
from contextlib import nullcontext
from itertools import accumulate
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import torch
from vllm.forward_context import override_forward_context
from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import QwenGatedDeltaNetAttention
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata

from experimental.dflash_310p_ascendc.bench_prefill_layer import profile_forward
from experimental.dflash_310p_ascendc.bench_target_attention import CASES
from scripts.replayssm.check_mnbt8192_runtime import inspect_runtime
from vllm_ascend._310p.operator_libraries import load_operator_library
from vllm_ascend._310p.ops.fla import gdn_310
from vllm_ascend.ops.gdn_attn_builder import GDNSpecCausalConv1dMetadata, GDNSpecDecodeMetadata

INDEX_UPDATE_MODES = ("index_put", "index_copy")
CONV_INPUT_MODES = ("gather_conv", "indexed_conv")
CONV_OUTPUT_MODES = ("packed_qkv", "direct_qkv")
CASES_MIXED = ("mixed8192", "mixed52_8192")
VALUE_HEADS = 16
HEAD_DIM = 128
DEFAULT_DRAFT_K = 7


def digest(tensor):
    output = hashlib.sha256()
    # Keep the largest speculative checkpoint pool out of host scratch.
    for part in tensor.split(16 if tensor.ndim == 4 else 512):
        output.update(memoryview(part.cpu().contiguous().numpy()).cast("B"))
    return output.hexdigest()


def make_metadata(prefill_lengths, spec_requests, window, device):
    def int32(values):
        return torch.tensor(values, dtype=torch.int32, device=device)

    layout = []
    for length in prefill_lengths:
        layout.append((True, length))
        layout.extend((False, window) for _ in range(spec_requests // len(prefill_lengths)))
    start = 0
    prefill_rows, spec_rows = [], []
    for is_prefill, length in layout:
        rows = prefill_rows if is_prefill else spec_rows
        rows.extend(range(start, start + length))
        start += length
    spec_tokens = spec_requests * window
    assert len(spec_rows) == spec_tokens
    spec_slots = int32(range(1, 1 + spec_tokens)).view(spec_requests, window)
    spec_offsets = int32(range(0, spec_tokens + 1, window))
    accepted = int32([1 + request % window for request in range(spec_requests)])
    # The worker uses two views of a single stable partition. The
    # speculative index view has a nonzero storage offset.
    token_order = torch.tensor([*prefill_rows, *spec_rows], dtype=torch.int64, device=device)
    non_spec_index, spec_index = token_order.split((len(prefill_rows), spec_tokens))
    metadata = GDNAttentionMetadata(
        num_prefills=len(prefill_lengths),
        num_prefill_tokens=sum(prefill_lengths),
        num_decodes=0,
        num_decode_tokens=0,
        num_spec_decodes=spec_requests,
        num_spec_decode_tokens=spec_tokens,
        num_actual_tokens=start,
        has_initial_state=torch.tensor([True, False, True, True], device=device),
        spec_query_start_loc=spec_offsets,
        non_spec_query_start_loc=int32([0, *accumulate(prefill_lengths)]),
        spec_state_indices_tensor=spec_slots,
        non_spec_state_indices_tensor=int32(range(1 + spec_tokens, 1 + spec_tokens + len(prefill_lengths))),
        spec_sequence_masks=torch.tensor([not is_prefill for is_prefill, _ in layout], device=device)
        if spec_requests
        else None,
        spec_token_indx=spec_index,
        non_spec_token_indx=non_spec_index,
        num_accepted_tokens=accepted,
    )
    metadata.spec_decode_metadata = GDNSpecDecodeMetadata(
        spec_causal_conv1d=GDNSpecCausalConv1dMetadata(spec_offsets, spec_slots, accepted),
        actual_seq_lengths=None,
    )
    return metadata


def run_case(name, device, args):
    lengths, _ = CASES[name]
    prefill_lengths = list(lengths[:4])
    num_spec = len(lengths) - len(prefill_lengths)
    window = args.draft_k + 1
    # Keep the measured total at 8192 rows when varying the verify width.
    prefill_lengths[-1] += (DEFAULT_DRAFT_K - args.draft_k) * num_spec
    meta = make_metadata(prefill_lengths, num_spec, window, device)
    slots = meta.num_spec_decode_tokens + meta.num_prefills + 2
    rows = meta.num_actual_tokens
    torch.manual_seed(553)

    def rand(shape, scale):
        return torch.randn(shape, device=device, dtype=torch.float16) * scale

    conv_seed = rand((slots, 10, 4096), 0.2)
    ssm_seed = rand((slots, VALUE_HEADS, HEAD_DIM, HEAD_DIM), 0.02)
    conv_state = conv_seed.clone()
    ssm_state = ssm_seed.clone()
    # Include the noncontiguous Q/K/V view emitted by the fused QKVZ linear.
    x = rand((rows, 6144), 0.25)[:, :4096]
    a = rand((rows, VALUE_HEADS), 0.2)
    b = rand((rows, VALUE_HEADS), 0.2)
    out = torch.empty((rows, VALUE_HEADS, HEAD_DIM), device=device, dtype=torch.float16)
    layer = SimpleNamespace(
        prefix="synthetic_gdn",
        key_dim=2048,
        value_dim=4096,
        tp_size=2,
        head_k_dim=HEAD_DIM,
        head_v_dim=HEAD_DIM,
        activation="silu",
        conv1d=SimpleNamespace(weight=rand((4096, 1, 4), 0.18), bias=None),
        A_log=torch.full((VALUE_HEADS,), -2.0, device=device, dtype=torch.float32),
        dt_bias=torch.zeros(VALUE_HEADS, device=device, dtype=torch.float32),
        kv_cache=(conv_state, ssm_state),
        cache_config=SimpleNamespace(mamba_cache_mode="align", enable_prefix_caching=True),
        speculative_config=SimpleNamespace(method="dflash"),
        use_replayssm_sd=False,
    )
    layer.rearrange_mixed_qkv = MethodType(QwenGatedDeltaNetAttention.rearrange_mixed_qkv, layer)
    context = SimpleNamespace(attn_metadata={layer.prefix: meta}, is_draft_model=False, capturing=False)
    config = SimpleNamespace(prefill_gdn_index_ops=False, prefill_gdn_flat_cat=args.image_profile != "baseline")

    def reset():
        conv_state.copy_(conv_seed)
        ssm_state.copy_(ssm_seed)
        out.fill_(float("nan"))
        torch.npu.synchronize()

    def call():
        gdn_310.AscendGatedDeltaNetAttention310._forward_core(layer, x, b, a, out)

    modes = INDEX_UPDATE_MODES
    if args.compare_indexed_conv:
        modes = CONV_INPUT_MODES
    elif args.compare_split_qkv:
        modes = CONV_OUTPUT_MODES
    elif args.image_profile is not None:
        modes = (args.image_profile,)
    ops = torch.ops.prefill_310p_conv
    dense_conv = SimpleNamespace(conv_tile32=ops.conv_tile32)
    if hasattr(ops, "conv_strided"):
        dense_conv.conv_strided = ops.conv_strided

    indexed_conv = SimpleNamespace(**vars(dense_conv))
    if hasattr(ops, "conv_indexed"):
        indexed_conv.conv_indexed = ops.conv_indexed

    def use_mode(mode):
        config.prefill_gdn_index_ops = mode not in ("index_put", "baseline")
        if mode in ("direct_qkv", "candidate"):
            return nullcontext()
        conv_ops = indexed_conv if mode in ("indexed_conv", "packed_qkv") else dense_conv
        return patch.object(torch.ops, "prefill_310p_conv", conv_ops)

    records = {}
    timing = {mode: [] for mode in modes}
    with (
        override_forward_context(context),
        patch.object(gdn_310, "get_ascend_config", return_value=config),
        patch.object(gdn_310, "enable_sp", return_value=False),
    ):
        for mode in modes:
            with use_mode(mode):
                reset()
                call()
                torch.npu.synchronize()
                assert torch.isfinite(out.cpu()).all()
                records[mode] = {"output": digest(out), "conv": digest(conv_state), "state": digest(ssm_state)}
                for cache, seed in ((conv_state, conv_seed), (ssm_state, ssm_seed)):
                    torch.testing.assert_close(cache[0].cpu(), seed[0].cpu(), rtol=0, atol=0)
                    torch.testing.assert_close(cache[-1].cpu(), seed[-1].cpu(), rtol=0, atol=0)
        if len(modes) == 2:
            assert records[modes[0]] == records[modes[1]], records
        for mode in (*modes, *reversed(modes)):
            with use_mode(mode):
                for _ in range(args.warmup):
                    reset()
                    call()
                samples = []
                for _ in range(args.repeats):
                    reset()
                    start = time.perf_counter_ns()
                    call()
                    torch.npu.synchronize()
                    samples.append((time.perf_counter_ns() - start) / 1_000_000)
                timing[mode].append({"p50_ms": statistics.median(samples), "samples_ms": samples})
        if args.trace is not None:
            for mode in modes:
                with use_mode(mode):
                    reset()
                    profile_forward(call, args.trace / name / mode)
    return {
        "name": name,
        "prefill_lengths": prefill_lengths,
        "spec_requests": num_spec,
        "draft_k": args.draft_k,
        "tokens": rows,
        "cache_mode": "align",
        "fingerprints": records,
        "timing": timing,
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--cases", nargs="+", choices=(*CASES_MIXED, "prefix8192", "prefix6144"), default=CASES_MIXED)
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=12)
    parser.add_argument("--trace", type=Path)
    parser.add_argument("--draft-k", type=int, choices=range(1, DEFAULT_DRAFT_K + 1), default=DEFAULT_DRAFT_K)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--compare-indexed-conv", action="store_true")
    modes.add_argument("--compare-split-qkv", action="store_true")
    modes.add_argument("--image-profile", choices=("baseline", "candidate"), help="Run one cumulative image profile")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.warmup < 0 or args.repeats < 1:
        parser.error("Expected nonnegative warmup and at least one repeat")
    torch.set_num_threads(1)
    device = torch.device(f"npu:{args.device}")
    torch.npu.set_device(device)
    torch.npu.set_compile_mode(jit_compile=False)
    runtime = inspect_runtime(args.package, args.device, check_conv=True, check_optional_prefill=True)
    if args.image_profile is not None:
        optimized = args.image_profile == "candidate"
        if any(runtime[key] != optimized for key in ("conv_strided", "conv_indexed", "conv_split_qkv")):
            raise RuntimeError("The loaded Conv1d bundle does not match the selected image profile")
    if (args.compare_indexed_conv or args.compare_split_qkv) and not hasattr(
        torch.ops.prefill_310p_conv, "conv_indexed"
    ):
        raise RuntimeError("The mixed benchmark requires the indexed Conv1d entry")
    if args.compare_split_qkv and not hasattr(torch.ops.prefill_310p_conv, "conv_split_qkv"):
        raise RuntimeError("The benchmark requires the direct Q/K/V Conv1d entry")
    if load_operator_library("librgdr_v310_cube_fp16_torch.so", "rgdr_v310_cube_fp16", "run_") is None:
        raise RuntimeError("The mixed benchmark requires the staged grouped RGDR library")
    with args.output.open("w", buffering=1) as output:
        print(json.dumps(runtime), file=output)
        for name in args.cases:
            row = json.dumps(run_case(name, device, args))
            print(row, file=output)
            print(row, flush=True)


if __name__ == "__main__":
    main()
