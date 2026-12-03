# SPDX-License-Identifier: Apache-2.0
"""Model-free 310P3 TP2-rank GDN-to-routed-MoE prefill chain."""

import argparse
import json
import math
import os
import statistics
import time
from datetime import timedelta
from itertools import accumulate
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.nn.functional as F
import torch_npu
from vllm.forward_context import override_forward_context

from experimental.chunk_gdr_310p_ascendc.bench_gdn_packing import CASES, fingerprint
from experimental.gmm_310p_ascendc.bench_moe_chain import make_weights
from scripts.replayssm.check_mnbt8192_runtime import inspect_runtime
from vllm_ascend._310p.fused_moe import grouped_topk_router
from vllm_ascend._310p.ops import prefill_qkvz
from vllm_ascend._310p.ops.fla.chunk_gated_delta_rule import _select_chunk_ho_ops, chunk_gated_delta_rule_310
from vllm_ascend._310p.ops.fla.fused_gdn_gating import fused_gdn_gating_pytorch
from vllm_ascend._310p.ops.gdn_prefill import prefill_conv, store_prefill_checkpoint
from vllm_ascend._310p.ops.prefill_gmm import EXPERTS, TOP_K, dispatch_prequantized, prefill_gmm_ops
from vllm_ascend.ops.linear import AscendUnquantizedLinearMethod

HIDDEN = 2048
HEAD_DIM = 128
KEY_HEADS = 8
VALUE_HEADS = 16
GATED_MODE = "flat_pad_gated"
GATE_ONLY_MODE = "flat_pad_gate_only"
GATED_MODES = (GATED_MODE, GATE_ONLY_MODE)
MODES = ("baseline", "flat", "flat_nz", "flat_pad", *GATED_MODES)


def weight(n, k, device):
    data = (torch.randn(n, k) * k**-0.5).half().to(device)
    return torch_npu.npu_format_cast(data, prefill_qkvz.FRACTAL_NZ)


def logits_for(rows, routing, device):
    row = torch.arange(rows)
    if routing == "skewed":
        row %= 13
    ids = (row[:, None] + 29 * torch.arange(TOP_K)) % EXPERTS
    selected = torch.linspace(1, -1, TOP_K, dtype=torch.float16).expand(rows, -1)
    return torch.full((rows, EXPERTS), -8.0, dtype=torch.float16).scatter_(1, ids, selected).to(device)


def fixture(device):
    layer = SimpleNamespace(prefix="model.layers.0.linear_attn.in_proj_qkvz", weight=weight(6144, HIDDEN, device))
    return SimpleNamespace(
        qkvz_layer=layer,
        qkvz=AscendUnquantizedLinearMethod(),
        ba=weight(2 * VALUE_HEADS, HIDDEN, device),
        out_proj=weight(HIDDEN, HIDDEN, device),
        norm=torch.ones(HIDDEN, device=device, dtype=torch.float16),
        head_norm=torch.ones(HEAD_DIM, device=device, dtype=torch.float16),
        a_log=torch.full((VALUE_HEADS,), -2.0, device=device),
        dt_bias=torch.full((VALUE_HEADS,), -2.0, device=device),
        conv_weight=(torch.randn(4, 4096) * 0.21).half().to(device),
        w1=make_weights(512, HIDDEN, device),
        w2=make_weights(HIDDEN, 256, device),
        router=grouped_topk_router.AscendGroupedTopKRouter310(TOP_K, EXPERTS, None, None),
    )


def exact_layout(conv_out, rows):
    # Match the packed split + concatenation in QwenGatedDeltaNetAttention.
    q_dim, v_dim = KEY_HEADS * HEAD_DIM, VALUE_HEADS * HEAD_DIM
    parts = torch.cat([part.reshape(-1) for part in conv_out.split((q_dim, q_dim, v_dim), dim=-1)])
    return tuple(
        part.reshape(1, rows, -1, HEAD_DIM) for part in parts.split((rows * q_dim, rows * q_dim, rows * v_dim))
    )


def output_delta(actual, expected, *, rows_per_chunk):
    max_abs = squared_error = squared_reference = 0.0
    outside = mismatches = 0
    for start in range(0, actual.size(0), rows_per_chunk):
        end = start + rows_per_chunk
        left = actual[start:end].cpu()
        right = expected[start:end].cpu()
        current, reference = left.float(), right.float()
        diff = current - reference
        max_abs = max(max_abs, diff.abs().max().item())
        squared_error += diff.square().sum().item()
        squared_reference += reference.square().sum().item()
        outside += (~torch.isclose(current, reference, atol=2**-12, rtol=2**-8)).count_nonzero().item()
        mismatches += (left.view(torch.int16) != right.view(torch.int16)).count_nonzero().item()
    return {
        "max_abs": max_abs,
        "relative_l2": math.sqrt(squared_error / max(squared_reference, 1e-24)),
        "outside_tolerance": outside,
        "exact_mismatches": mismatches,
        "elements": actual.numel(),
    }


def measure_case(f, lengths, routing, device, modes, warmup, repeats, tp2=False):
    rows = sum(lengths)
    requests = len(lengths)
    # Both ranks receive the same residual but use different local weights and caches.
    input_rng = torch.Generator().manual_seed(8192) if tp2 else None
    x = (torch.randn(rows, HIDDEN, generator=input_rng) * 0.125).half().to(device)
    logits = logits_for(rows, routing, device)
    offsets = torch.tensor([0, *accumulate(lengths)], device=device, dtype=torch.int32)
    slots = torch.arange(1, 1 + requests, device=device, dtype=torch.int32)
    warm = torch.arange(requests, device=device, dtype=torch.int32).remainder(2).bool()
    conv_state_seed = (torch.randn(requests + 2, 10, 4096) * 0.2).half().to(device)
    conv_state = conv_state_seed.clone()
    state_seed = (torch.randn(requests + 2, VALUE_HEADS, HEAD_DIM, HEAD_DIM) * 0.02).half().to(device)
    state = state_seed.clone()
    # Covers both zero and valid initial SSM state at entry.
    initial = state_seed[slots.long()].masked_fill(~warm[:, None, None, None], 0)
    ops = prefill_gmm_ops()
    mode = "baseline"
    padded_cu = [0, *accumulate((length + 63) // 64 * 64 for length in lengths)]
    if tuple(op.__name__ for op in _select_chunk_ho_ops(torch.ops._C_ascend, 128, 128, initial, padded_cu)) != (
        "chunk_gated_delta_rule_fwd_h",
        "chunk_fwd_o",
    ):
        raise RuntimeError("Packed prefill is expected to use the paired legacy GDN H/O kernels")

    def reset():
        conv_state.copy_(conv_state_seed)
        state.copy_(state_seed)
        torch.npu.synchronize()

    def call(diagnostic=None):
        normed, _ = torch_npu.npu_rms_norm(x, f.norm, 1e-6)
        projection = f.qkvz.apply(f.qkvz_layer, normed)
        mixed, z = projection.split((4096, HIDDEN), dim=-1)
        b, a = F.linear(normed, f.ba).split(VALUE_HEADS, dim=-1)
        conv_out = prefill_conv(mixed, f.conv_weight, conv_state, offsets, slots, warm)
        if conv_out is None:
            raise RuntimeError("Tiled prefill Conv1d declined the packed QKV input")
        q, k, v = exact_layout(conv_out, rows)
        g, beta = fused_gdn_gating_pytorch(f.a_log, a.contiguous(), b.contiguous(), f.dt_bias)
        gdn, checkpoint = chunk_gated_delta_rule_310(
            q,
            k,
            v,
            g,
            beta,
            initial_state=initial,
            output_final_state=True,
            cu_seqlens=offsets,
            use_qk_l2norm_in_kernel=True,
            flat_varlen_padding=mode != "baseline",
        )
        store_prefill_checkpoint(state, slots, checkpoint.to(state.dtype), allow_index_copy=True)
        gdn = gdn.reshape(-1, HEAD_DIM)
        if mode in GATED_MODES:
            gate = z.view(rows, VALUE_HEADS, HEAD_DIM)
            normed_gdn = None
            if mode == GATE_ONLY_MODE or diagnostic is not None:
                normed_gdn, _ = torch_npu.npu_rms_norm(gdn, f.head_norm, 1e-6)
            kernel_input, variant = (normed_gdn, 4) if mode == GATE_ONLY_MODE else (gdn, 3)
            fused_op = torch.ops.prefill_310p_gated_norm.forward
            gated, _ = fused_op(kernel_input, gate, f.head_norm, 1e-6, variant)
            if diagnostic is not None:
                dense_gate = z.reshape(-1, HEAD_DIM)
                native_gated = normed_gdn * F.silu(dense_gate)
                fused_dense, _ = fused_op(kernel_input, dense_gate, f.head_norm, 1e-6, variant)
                diagnostic["input_formats"] = [torch_npu.get_npu_format(t) for t in (kernel_input, gate, dense_gate)]
                diagnostic["gate_stride"] = list(gate.stride())
                diagnostic["gate_offset"] = gate.storage_offset()
                diagnostic["packed_vs_native"] = output_delta(gated, native_gated, rows_per_chunk=8192)
                diagnostic["packed_vs_dense"] = output_delta(gated, fused_dense, rows_per_chunk=8192)
        else:
            gdn, _ = torch_npu.npu_rms_norm(gdn, f.head_norm, 1e-6)
            gated = gdn * F.silu(z.reshape(-1, HEAD_DIM))
        projected = F.linear(gated.reshape(rows, HIDDEN), f.out_proj)
        if tp2:
            dist.all_reduce(projected)
        hidden = x + projected
        moe_in, _ = torch_npu.npu_rms_norm(hidden, f.norm, 1e-6)
        probs, ids = f.router._compute_routing(moe_in, logits, torch.int32)
        quant, scale, reverse_map, groups = dispatch_prequantized(moe_in, ids)
        groups = groups.to(torch.int64)
        intermediate = torch_npu.npu_swiglu(ops.gmm1(quant, *f.w1, groups, scale))
        expert_out = ops.gmm2(intermediate, *f.w2, groups)
        moe = torch_npu.npu_moe_token_unpermute(expert_out, reverse_map.abs(), probs=probs)
        if tp2:
            dist.all_reduce(moe)
        return moe + hidden, checkpoint, ids

    # Measure the whole chain on one stream, with state reset before each sample.
    cases = []
    flat_pad_output = None
    test_gated = any(mode in GATED_MODES for mode in modes)
    for mode in modes:
        flags = SimpleNamespace(
            prefill_qkvz_nz=mode == "flat_nz", prefill_qkvz_pad_row=mode in ("flat_pad", *GATED_MODES)
        )
        with patch.object(prefill_qkvz, "get_ascend_config", return_value=flags):
            reset()
            diagnostic = {} if mode in GATED_MODES else None
            out, checkpoint, routed = call(diagnostic)
            torch.npu.synchronize()
            output_cpu = out.cpu()
            if not bool(torch.isfinite(output_cpu).all()):
                raise AssertionError("Nonfinite layer output")
            digests = {
                "output": fingerprint(out),
                "conv_state": fingerprint(conv_state),
                "checkpoint": fingerprint(checkpoint),
                "gdn_state": fingerprint(state),
                "routes": fingerprint(routed),
            }
            numeric = None
            if test_gated:
                if mode == "flat_pad":
                    flat_pad_output = output_cpu
                elif mode in GATED_MODES:
                    numeric = output_delta(output_cpu, flat_pad_output, rows_per_chunk=512)
                    numeric["gated_output"] = diagnostic
            del output_cpu
            del out, checkpoint, routed
            for _ in range(warmup):
                reset()
                call()
            samples = []
            for _ in range(repeats):
                reset()
                if tp2:
                    dist.barrier()
                    torch.npu.synchronize(device)
                start = time.perf_counter_ns()
                call()
                torch.npu.synchronize()
                samples.append((time.perf_counter_ns() - start) / 1_000_000)
            reset()
            current = torch.npu.memory_allocated(device)
            torch.npu.reset_peak_memory_stats(device)
            outputs = call()
            torch.npu.synchronize()
            peak = (torch.npu.max_memory_allocated(device) - current) / (1024 * 1024)
            del outputs
        sample = {
            "mode": mode,
            "p50_ms": statistics.median(samples),
            "p90_ms": sorted(samples)[(9 * repeats - 1) // 10],
            "peak_allocated_mib": peak,
            "fingerprints": digests,
        }
        if numeric is not None:
            sample["gated_vs_flat_pad"] = numeric
        if tp2:
            sample["wall_ms"] = samples
        cases.append(sample)
    for case in cases:
        for name, digest in cases[0]["fingerprints"].items():
            if name == "output" and case["mode"] in GATED_MODES:
                continue  # The experiment above compares this output numerically.
            if case["fingerprints"][name] != digest:
                raise AssertionError(f"{case['mode']} changed {name} for {lengths}/{routing}")
    return {"lengths": lengths, "tokens": rows, "routing": routing, "cases": cases}


@torch.inference_mode()
def run(args, device, rank):
    torch.manual_seed(313 if rank is None else 313 + rank)
    runtime = inspect_runtime(args.package, device.index, check_conv=True)
    if any(mode in GATED_MODES for mode in args.modes):
        torch.ops.load_library(str(args.gated_norm_library.resolve(strict=True)))
    f = fixture(device)
    context = SimpleNamespace(attn_metadata={"gdn": SimpleNamespace(num_prefills=1)}, is_draft_model=False)
    cases = []
    with (
        override_forward_context(context),
        patch.object(grouped_topk_router, "_has_target_prefill", return_value=True),
    ):
        for case in args.cases:
            for routing in args.routing:
                result = measure_case(f, CASES[case], routing, device, args.modes, args.warmup, args.repeats, args.tp2)
                print(json.dumps(result), flush=True)
                cases.append(result)
    passed = all(
        not sample.get("gated_vs_flat_pad", {}).get(
            "exact_mismatches" if sample["mode"] == GATE_ONLY_MODE else "outside_tolerance", 0
        )
        for case in cases
        for sample in case["cases"]
    )
    report = {
        "runtime": runtime,
        "warmup": args.warmup,
        "repeats": args.repeats,
        "cases": cases,
        "status": "PASSED" if passed else "FAILED",
    }
    output = args.output
    if rank is not None:
        report.update({"scope": "single_layer_tp2_proxy", "rank": rank, "all_reduces_per_layer": 2})
        output = output.with_name(f"{output.stem}.rank{rank}{output.suffix}")
    output.write_text(json.dumps(report, indent=2) + "\n")
    if not passed:
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--cases", nargs="+", choices=sorted(CASES), default=("irregular8192", "mixed8192"))
    parser.add_argument("--routing", nargs="+", choices=("balanced", "skewed"), default=("balanced", "skewed"))
    parser.add_argument("--modes", nargs="+", choices=MODES, default=("baseline", "flat", "flat_nz"))
    parser.add_argument("--gated-norm-library", type=Path)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=25)
    parser.add_argument("--tp2", action="store_true", help="Use two local torchrun ranks and HCCL all-reduces")
    args = parser.parse_args()
    if args.warmup < 0 or args.repeats < 1:
        parser.error("warmup must be nonnegative and repeats must be positive")
    gated_positions = [i for i, mode in enumerate(args.modes) if mode in GATED_MODES]
    if gated_positions and (args.gated_norm_library is None or "flat_pad" not in args.modes[: gated_positions[0]]):
        parser.error("gated modes require --gated-norm-library and a preceding flat_pad mode")
    if args.tp2 and (os.environ.get("WORLD_SIZE") != "2" or os.environ.get("LOCAL_WORLD_SIZE") != "2"):
        parser.error("--tp2 requires torchrun --standalone --nproc-per-node=2")

    rank = int(os.environ["LOCAL_RANK"]) if args.tp2 else None
    device = torch.device(f"npu:{args.device if rank is None else rank}")
    torch.set_num_threads(1)
    torch.npu.set_device(device)
    torch.npu.set_compile_mode(jit_compile=False)
    torch.npu.config.allow_internal_format = True
    if args.tp2:
        dist.init_process_group("hccl", timeout=timedelta(seconds=120))
    try:
        run(args, device, rank)
    finally:
        if args.tp2:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
