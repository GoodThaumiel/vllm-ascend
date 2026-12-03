# SPDX-License-Identifier: Apache-2.0
"""Model-free 310P3 GDN, full attention and routed MoE prefill timing."""

import argparse
import json
import math
import os
import statistics
import time
from contextlib import ExitStack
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
from experimental.dflash_310p_ascendc import bench_target_attention as target_attention
from experimental.gmm_310p_ascendc.bench_moe_chain import make_weights
from scripts.replayssm.check_mnbt8192_runtime import inspect_runtime
from vllm_ascend._310p.attention import attention_v1
from vllm_ascend._310p.attention.metadata_builder import set_query_lens_cpu
from vllm_ascend._310p.fused_moe import grouped_topk_router
from vllm_ascend._310p.ops import prefill_qkvz
from vllm_ascend._310p.ops.fla.chunk_gated_delta_rule import _select_chunk_ho_ops, chunk_gated_delta_rule_310
from vllm_ascend._310p.ops.fla.fused_gdn_gating import fused_gdn_gating_pytorch
from vllm_ascend._310p.ops.gdn_prefill import prefill_conv, store_prefill_checkpoint
from vllm_ascend._310p.ops.layernorm import AscendGemmaRMSNorm310
from vllm_ascend._310p.ops.prefill_gmm import EXPERTS, TOP_K, dispatch_prequantized, prefill_gmm_ops
from vllm_ascend._310p.ops.prefill_q_norm import load_prefill_gated_norm_library, prefill_gdn_gated_norm
from vllm_ascend.device.device_op import Ascend310PDeviceAdaptor
from vllm_ascend.ops.linear import AscendUnquantizedLinearMethod

HIDDEN = 2048
HEAD_DIM = 128
KEY_HEADS = 8
VALUE_HEADS = 16
GATED_MODE = "flat_pad_gated"
GATE_ONLY_MODE = "flat_pad_gate_only"
GATED_MODES = (GATED_MODE, GATE_ONLY_MODE)
MODES = ("baseline", "flat", "flat_nz", "flat_pad", *GATED_MODES)
HYBRID_CASES = ("prefix8192", "ragged8192", "odd8192", "prefix6144")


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


def hybrid_attention(case, device):
    lengths, contexts = target_attention.CASES[case]
    page, max_len = 64, 4096
    dim, heads = target_attention.HEAD_DIM, target_attention.QUERY_HEADS
    if not target_attention.is_compressed_mask_supported():
        raise RuntimeError("The hybrid benchmark requires compressed SplitFuse")
    target_attention.AttentionMaskBuilder310(device, max_len)
    _, (keys, values), table, _, _ = target_attention.make_case(lengths, contexts, page, max_len, device)
    slots = []
    for pages, length, context in zip(table.cpu(), lengths, contexts, strict=True):
        positions = torch.arange(context - length, context)
        slots.append(pages[positions // page] * page + positions % page)
    slot_mapping = torch.cat(slots).to(device=device, dtype=torch.int32)
    metadata = attention_v1.AscendMetadata(
        attn_state=attention_v1.AscendAttentionState.ChunkedPrefill,
        num_actual_tokens=sum(lengths),
        num_prefills=len(lengths),
        seq_lens=torch.tensor(contexts, device=device, dtype=torch.int32),
        seq_lens_list=list(contexts),
        block_tables=table,
        causal=True,
    )
    set_query_lens_cpu(metadata, torch.tensor(lengths, dtype=torch.int32))
    impl = object.__new__(attention_v1.AscendAttentionBackendImpl310)
    impl.support_compressed_mask = True
    impl.head_size, impl.num_heads, impl.num_kv_heads = dim, heads, 1
    impl.sliding_window = impl.sinks = None
    impl.scale = dim**-0.5
    impl.key_cache, impl.value_cache = keys, values
    qkv = weight(2 * (heads + 1) * dim, HIDDEN, device)
    head_norm = torch.ones(dim, device=device, dtype=torch.float16)
    output = torch.empty((sum(lengths), heads, dim), device=device, dtype=torch.float16)

    def attend(normed):
        q_gate, k, v = F.linear(normed, qkv).split((2 * heads * dim, dim, dim), dim=-1)
        q, gate = q_gate.reshape(-1, heads, 2 * dim).chunk(2, dim=-1)
        # Synthetic projected inputs stand in for the positional transform.
        q, _ = torch_npu.npu_rms_norm(q.contiguous(), head_norm, 1e-6)
        k, _ = torch_npu.npu_rms_norm(k.contiguous(), head_norm, 1e-6)
        Ascend310PDeviceAdaptor.reshape_and_cache(
            k.view(-1, 1, dim), v.contiguous().view(-1, 1, dim), keys, values, slot_mapping
        )
        impl.forward_chunked_prefill_310(q, metadata, output)
        return (output * torch.sigmoid(gate)).reshape(-1, HIDDEN)

    return SimpleNamespace(attend=attend, metadata=metadata, keys=keys, values=values, contexts=contexts)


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


def compare_hybrid(reference, current):
    keys = ("scope", "rank", "gdn_layers", "full_attention_layers", "kv_page_tokens")
    if reference["status"] != "PASSED" or any(reference.get(key) != current.get(key) for key in keys):
        raise ValueError("Reference is incompatible with the current hybrid run")
    if reference["warmup"] != current["warmup"] or reference["repeats"] != current["repeats"]:
        raise ValueError("Reference and current hybrid runs need the same warmup and repeat counts")
    old_cases = {(case["name"], case["routing"]): case for case in reference["cases"]}
    current_cases = {(case["name"], case["routing"]): case for case in current["cases"]}
    if old_cases.keys() != current_cases.keys():
        raise ValueError("Reference and current hybrid runs use different workloads")
    comparisons = []
    for key, result in current_cases.items():
        previous = old_cases[key]
        if result["tokens"] != previous["tokens"] or any(
            tuple(result[field]) != tuple(previous[field]) for field in ("lengths", "context_lengths")
        ):
            raise ValueError(f"Reference lengths differ for {key}")
        (old_sample,) = previous["cases"]
        (new_sample,) = result["cases"]
        differences = [
            name
            for name, digest in old_sample["fingerprints"].items()
            if new_sample["fingerprints"].get(name) != digest
        ]
        comparisons.append(
            {
                "name": result["name"],
                "routing": result["routing"],
                "reference_p50_ms": old_sample["p50_ms"],
                "current_p50_ms": new_sample["p50_ms"],
                "p50_reduction": 1.0 - new_sample["p50_ms"] / old_sample["p50_ms"],
                "different_fingerprints": differences,
            }
        )
    return comparisons


def profile_forward(call, output_dir):
    from torch_npu import profiler

    output_dir.mkdir(parents=True, exist_ok=True)
    config = profiler._ExperimentalConfig(
        profiler_level=profiler.ProfilerLevel.Level1,
        aic_metrics=profiler.AiCMetrics.PipeUtilization,
        export_type=profiler.ExportType.Text,
    )
    with profiler.profile(
        activities=[profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.NPU],
        on_trace_ready=profiler.tensorboard_trace_handler(str(output_dir)),
        experimental_config=config,
        schedule=lambda step: profiler.ProfilerAction.RECORD_AND_SAVE if step == 0 else profiler.ProfilerAction.NONE,
    ) as recording:
        with torch.profiler.record_function("REPLAYSSM_PREFILL_PROXY"):
            call()
            torch.npu.synchronize()
        recording.step()


def production_moe(f):
    from vllm_ascend._310p.fused_moe.token_dispatcher import TokenDispatcherWithAllGather310
    from vllm_ascend._310p.quantization.methods.w8a8_dynamic import AscendW8A8DynamicFusedMoEMethod310
    from vllm_ascend.ops.fused_moe.dataclass.fused_experts import build_fused_experts_input
    from vllm_ascend.ops.fused_moe.dataclass.moe_mlp import build_mlp_compute_input
    from vllm_ascend.ops.fused_moe.dataclass.token_dispatcher import build_token_dispatch_input
    from vllm_ascend.ops.fused_moe.moe_mlp import apply_moe_mlp
    from vllm_ascend.quantization.methods.base import QuantType

    dispatcher = TokenDispatcherWithAllGather310(top_k=TOP_K, num_experts=EXPERTS, num_local_experts=EXPERTS)
    method = object.__new__(AscendW8A8DynamicFusedMoEMethod310)
    # The fixture uses one TP2-shaped weight shard even when HCCL is disabled.
    method.prefill_gmm_tp2 = True
    layer = SimpleNamespace(
        w13_weight=f.w1[0],
        w13_weight_scale=f.w1[1],
        w2_weight=f.w2[0],
        w2_weight_scale=f.w2[1],
        ascend_expert_map=None,
        global_redundant_expert_num=0,
    )

    def call(hidden_states, probs, ids):
        fused = build_fused_experts_input(
            hidden_states=hidden_states,
            topk_weights=probs,
            topk_ids=ids,
            layer=layer,
            quant_type=QuantType.W8A8,
            dynamic_eplb=False,
            prequantize_gmm1=True,
        )
        dispatched = dispatcher.token_dispatch(build_token_dispatch_input(fused_experts_input=fused))
        compute = build_mlp_compute_input(
            fused_experts_input=fused, token_dispatch_output=dispatched, use_fusion_ops=False
        )
        expert_out, _ = apply_moe_mlp(compute, method)
        return dispatcher.token_combine(expert_out, dispatched.combine_metadata)

    return call


def measure_case(f, lengths, routing, device, args, context, attention=None, profile_dir=None):
    tp2 = args.tp2
    rows = sum(lengths)
    requests = len(lengths)
    # Both ranks receive the same residual but use different local weights and caches.
    input_rng = torch.Generator().manual_seed(8192) if tp2 else None
    x = (torch.randn(rows, HIDDEN, generator=input_rng) * 0.125).half().to(device)
    logits = logits_for(rows, routing, device)
    offsets = torch.tensor([0, *accumulate(lengths)], device=device, dtype=torch.int32)
    slots = torch.arange(1, 1 + requests, device=device, dtype=torch.int32)
    warm = torch.arange(requests, device=device, dtype=torch.int32).remainder(2).bool()
    gdn_layers = 3 if attention else 1
    conv_seeds = [(torch.randn(requests + 2, 10, 4096) * 0.2).half().to(device) for _ in range(gdn_layers)]
    state_seeds = [
        (torch.randn(requests + 2, VALUE_HEADS, HEAD_DIM, HEAD_DIM) * 0.02).half().to(device) for _ in range(gdn_layers)
    ]
    conv_states = [seed.clone() for seed in conv_seeds]
    states = [seed.clone() for seed in state_seeds]
    # A shared prefix supplies an initial GDN state for every request in the hybrid block.
    if attention:
        warm.fill_(True)
    initials = [seed[slots.long()].masked_fill(~warm[:, None, None, None], 0) for seed in state_seeds]
    ops = prefill_gmm_ops()
    model_moe = production_moe(f) if args.moe_path != "manual" else None
    gemma = None
    if args.hidden_norm != "manual":
        gamma_offset = torch.randn(HIDDEN, generator=torch.Generator().manual_seed(2048)) * 0.125
        gemma = SimpleNamespace(weight=gamma_offset.half().to(device), variance_epsilon=1e-6)

    def norm_hidden(x):
        if gemma is None:
            y, _ = torch_npu.npu_rms_norm(x, f.norm, 1e-6)
            return y
        return AscendGemmaRMSNorm310.forward_oot(gemma, x)

    mode = "baseline"
    padded_cu = [0, *accumulate((length + 63) // 64 * 64 for length in lengths)]
    if tuple(op.__name__ for op in _select_chunk_ho_ops(torch.ops._C_ascend, 128, 128, initials[0], padded_cu)) != (
        "chunk_gated_delta_rule_fwd_h",
        "chunk_fwd_o",
    ):
        raise RuntimeError("Packed prefill is expected to use the paired legacy GDN H/O kernels")

    def reset():
        for dst, seed in zip(conv_states + states, conv_seeds + state_seeds, strict=True):
            dst.copy_(seed)
        if attention:
            # Every timed forward builds a new schedule. All query KV slots are overwritten before use.
            getattr(context, "splitfuse_prefill_schedules", {}).clear()
        torch.npu.synchronize()

    def gdn_attention(normed, conv_state, state, initial, diagnostic):
        projection = f.qkvz.apply(f.qkvz_layer, normed)
        mixed, z = projection.split((4096, HIDDEN), dim=-1)
        b, a = F.linear(normed, f.ba).split(VALUE_HEADS, dim=-1)
        conv_out = prefill_conv(
            mixed, f.conv_weight, conv_state, offsets, slots, warm, split_qkv=args.conv_output == "split"
        )
        if conv_out is None:
            raise RuntimeError("Tiled prefill Conv1d declined the packed QKV input")
        if args.conv_output == "split":
            if not isinstance(conv_out, tuple):
                raise RuntimeError("Prefill Conv1d declined the requested direct Q/K/V output")
            q, k, v = conv_out
        else:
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
        if args.gdn_gate != "native":
            gated = prefill_gdn_gated_norm(
                gdn.view(rows, VALUE_HEADS, HEAD_DIM),
                z.view(rows, VALUE_HEADS, HEAD_DIM),
                f.head_norm,
                1e-6,
                folded=args.gdn_gate == "folded",
            )
            if gated is None:
                raise RuntimeError("The GDN prefill dispatch declined the packed gate")
            return gated.flatten(-2), checkpoint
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
        return gated.reshape(rows, HIDDEN), checkpoint

    def finish_layer(residual, attn_out):
        projected = F.linear(attn_out, f.out_proj)
        if tp2:
            dist.all_reduce(projected)
        if gemma is None:
            hidden = residual + projected
            moe_in = norm_hidden(hidden)
        else:
            moe_in, hidden = AscendGemmaRMSNorm310.forward_oot(gemma, projected, residual)
        probs, ids = f.router._compute_routing(moe_in, logits, torch.int32)
        if model_moe is None:
            quant, scale, reverse_map, groups = dispatch_prequantized(moe_in, ids)
            groups = groups.to(torch.int64)
            intermediate = torch_npu.npu_swiglu(ops.gmm1(quant, *f.w1, groups, scale))
            expert_out = ops.gmm2(intermediate, *f.w2, groups)
            moe = torch_npu.npu_moe_token_unpermute(expert_out, reverse_map.abs(), probs=probs)
        else:
            moe = model_moe(moe_in, probs, ids)
        if tp2:
            dist.all_reduce(moe)
        return moe + hidden, ids

    def call(diagnostic=None):
        hidden = x
        checkpoints, routes = [], []
        for conv_state, state, initial in zip(conv_states, states, initials, strict=True):
            normed = norm_hidden(hidden)
            attn_out, checkpoint = gdn_attention(normed, conv_state, state, initial, diagnostic)
            hidden, ids = finish_layer(hidden, attn_out)
            checkpoints.append(checkpoint)
            routes.append(ids)
        if attention:
            normed = norm_hidden(hidden)
            hidden, ids = finish_layer(hidden, attention.attend(normed))
            routes.append(ids)
        return hidden, checkpoints, routes

    # Measure the whole chain on one stream, with state reset before each sample.
    cases = []
    flat_pad_output = None
    test_gated = any(mode in GATED_MODES for mode in args.modes)
    for mode in args.modes:
        flags = SimpleNamespace(
            prefill_qkvz_nz=mode == "flat_nz", prefill_qkvz_pad_row=mode in ("flat_pad", *GATED_MODES)
        )
        with patch.object(prefill_qkvz, "get_ascend_config", return_value=flags):
            reset()
            diagnostic = {} if mode in GATED_MODES else None
            out, checkpoints, routes = call(diagnostic)
            torch.npu.synchronize()
            output_cpu = out.cpu()
            if not bool(torch.isfinite(output_cpu).all()):
                raise AssertionError("Nonfinite layer output")
            digests = {
                "output": fingerprint(out),
                "conv_state": [fingerprint(tensor) for tensor in conv_states],
                "checkpoint": [fingerprint(tensor) for tensor in checkpoints],
                "gdn_state": [fingerprint(tensor) for tensor in states],
                "routes": [fingerprint(tensor) for tensor in routes],
            }
            segments = 0
            if attention:
                digests["attention_kv"] = [fingerprint(attention.keys), fingerprint(attention.values)]
                schedule = getattr(context, "splitfuse_prefill_schedules", {}).get(id(attention.metadata))
                if args.split_attention != (schedule is not None):
                    raise AssertionError("SplitFuse dispatch disagrees with --split-attention")
                if schedule is not None:
                    segments = schedule.query_lens.numel()
            else:
                digests.update({name: value[0] for name, value in digests.items() if isinstance(value, list)})
            numeric = None
            if test_gated:
                if mode == "flat_pad":
                    flat_pad_output = output_cpu
                elif mode in GATED_MODES:
                    numeric = output_delta(output_cpu, flat_pad_output, rows_per_chunk=512)
                    numeric["gated_output"] = diagnostic
            del output_cpu
            del out, checkpoints, routes
            for _ in range(args.warmup):
                reset()
                call()
            samples = []
            for _ in range(args.repeats):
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
            if profile_dir is not None:
                reset()
                profile_forward(call, profile_dir / mode)
        sample = {
            "mode": mode,
            "p50_ms": statistics.median(samples),
            "p90_ms": sorted(samples)[(9 * args.repeats - 1) // 10],
            "peak_allocated_mib": peak,
            "fingerprints": digests,
        }
        if numeric is not None:
            sample["gated_vs_flat_pad"] = numeric
        if attention:
            sample["attention_segments"] = segments
        if tp2 or attention:
            sample["wall_ms"] = samples
        if profile_dir is not None:
            sample["profile_dir"] = str(profile_dir / mode)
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
    if args.gdn_gate != "native" and load_prefill_gated_norm_library() is None:
        raise RuntimeError("The selected operator bundle does not include the GDN gated norm")
    f = fixture(device)
    context = SimpleNamespace(attn_metadata={"gdn": SimpleNamespace(num_prefills=1)}, is_draft_model=False)
    cases = []
    with (
        ExitStack() as stack,
        override_forward_context(context),
        patch.object(grouped_topk_router, "_has_target_prefill", return_value=True),
        patch.object(
            attention_v1,
            "get_ascend_config",
            return_value=SimpleNamespace(prefill_splitfuse_query_split=args.split_attention),
        ),
    ):
        if args.moe_path != "manual":
            from vllm_ascend._310p.fused_moe import token_dispatcher
            from vllm_ascend._310p.quantization.methods import w8a8_dynamic

            if args.moe_path == "production-indexed" and not hasattr(prefill_gmm_ops(), "gmm1_indexed"):
                raise RuntimeError("The selected GMM bundle does not register gmm1_indexed")
            if args.moe_path == "production-gather":
                # Both measurements can share one binary and differ only at the GMM1 dispatch.
                stack.enter_context(patch.object(token_dispatcher, "prefill_gmm_ops", return_value=SimpleNamespace()))
            if rank is None:
                stack.enter_context(patch.object(w8a8_dynamic, "get_tensor_model_parallel_rank", return_value=0))

        if args.hidden_norm != "manual":
            from vllm_ascend._310p.ops import prefill_q_norm

            if args.hidden_norm == "gemma-native":
                stack.enter_context(patch.object(prefill_q_norm, "_supports_hidden_norm", return_value=False))
            else:
                if prefill_q_norm.load_prefill_hidden_norm_library() is None:
                    raise RuntimeError("The selected operator bundle does not include hidden RMSNorm")
                ops = torch.ops.prefill_310p_hidden_norm
                if args.hidden_norm in ("gemma-unprefetched", "gemma-prefetched") and not (
                    hasattr(ops, "forward_prefetch") and hasattr(ops, "with_residual_prefetch")
                ):
                    raise RuntimeError("The selected operator bundle does not include hidden RMSNorm prefetch")
                if args.hidden_norm == "gemma-unprefetched":
                    baseline_ops = SimpleNamespace(forward=ops.forward, with_residual=ops.with_residual)
                    stack.enter_context(patch.object(torch.ops, "prefill_310p_hidden_norm", baseline_ops))

        if args.conv_input is not None:
            ops = torch.ops.prefill_310p_conv
            if not hasattr(ops, "conv_strided"):
                raise RuntimeError("The selected Conv1d bundle does not support strided input")
            if args.conv_input == "packed":
                stack.enter_context(
                    patch.object(torch.ops, "prefill_310p_conv", SimpleNamespace(conv_tile32=ops.conv_tile32))
                )

        for case in args.hybrid_cases or args.cases:
            attention = None
            if args.hybrid_cases:
                attention = hybrid_attention(case, device)
                context.attn_metadata["target"] = attention.metadata
            lengths = target_attention.CASES[case][0] if attention else CASES[case]
            for routing in args.routing:
                profile_dir = args.profile_dir
                if profile_dir is not None:
                    if rank is not None:
                        profile_dir /= f"rank{rank}"
                    profile_dir = profile_dir / case / routing
                result = measure_case(f, lengths, routing, device, args, context, attention, profile_dir)
                result["name"] = case
                if attention:
                    result["context_lengths"] = attention.contexts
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
        "moe_path": args.moe_path,
        "hidden_norm": args.hidden_norm,
        "conv_input": args.conv_input or "auto",
        "conv_output": args.conv_output,
        "gdn_gate": args.gdn_gate,
        "warmup": args.warmup,
        "repeats": args.repeats,
        "cases": cases,
        "status": "PASSED" if passed else "FAILED",
    }
    output = args.output
    if args.hybrid_cases:
        report.update(
            {
                "scope": "four_layer_hybrid_tp2_proxy" if args.tp2 else "four_layer_hybrid_single_rank_proxy",
                "gdn_layers": 3,
                "full_attention_layers": 1,
                "split_attention": args.split_attention,
                "kv_page_tokens": 64,
            }
        )
    if rank is not None:
        report.setdefault("scope", "single_layer_tp2_proxy")
        report.update({"rank": rank, "all_reduces_per_layer": 2})
        output = output.with_name(f"{output.stem}.rank{rank}{output.suffix}")
    if args.reference is not None:
        reference = args.reference
        if rank is not None:
            reference = reference.with_name(f"{reference.stem}.rank{rank}{reference.suffix}")
        report["reference"] = str(reference)
        report["comparison"] = compare_hybrid(json.loads(reference.read_text()), report)
        passed = passed and all(not sample["different_fingerprints"] for sample in report["comparison"])
        report["status"] = "PASSED" if passed else "FAILED"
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
    parser.add_argument("--hybrid-cases", nargs="+", choices=HYBRID_CASES)
    parser.add_argument("--split-attention", action="store_true")
    parser.add_argument("--moe-path", choices=("manual", "production-gather", "production-indexed"), default="manual")
    parser.add_argument(
        "--hidden-norm",
        choices=("manual", "gemma-native", "gemma-tiled", "gemma-unprefetched", "gemma-prefetched"),
        default="manual",
    )
    parser.add_argument("--conv-input", choices=("packed", "strided"), help="Isolate the Conv1d projection view")
    parser.add_argument("--conv-output", choices=("packed", "split"), default="packed")
    parser.add_argument("--gdn-gate", choices=("native", "packed", "folded"), default="native")
    parser.add_argument("--reference", type=Path, help="Compare fingerprints and p50 with a matched hybrid run")
    parser.add_argument("--profile-dir", type=Path, help="Export a separate device trace after unprofiled timing")
    args = parser.parse_args()
    if args.warmup < 0 or args.repeats < 1:
        parser.error("warmup must be nonnegative and repeats must be positive")
    gated_positions = [i for i, mode in enumerate(args.modes) if mode in GATED_MODES]
    if args.gdn_gate != "native" and gated_positions:
        parser.error("--gdn-gate selects the prefill dispatch without experimental gated modes")
    if gated_positions and (args.gated_norm_library is None or "flat_pad" not in args.modes[: gated_positions[0]]):
        parser.error("gated modes require --gated-norm-library and a preceding flat_pad mode")
    if args.hybrid_cases and gated_positions:
        parser.error("the hybrid benchmark supports the main prefill modes")
    if args.split_attention and not args.hybrid_cases:
        parser.error("--split-attention requires --hybrid-cases")
    if args.reference is not None and (not args.hybrid_cases or len(args.modes) != 1):
        parser.error("--reference requires --hybrid-cases and exactly one --modes entry")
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
