# SPDX-License-Identifier: Apache-2.0
"""Capture the B64/K5 target attention, GDN and MoE operators in one ACLGraph."""

import argparse
import json
import math
import statistics
import time
import traceback
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import torch
import torch_npu

from experimental.dflash_310p_ascendc.bench_target_attention import (
    CASES,
    HEAD_DIM,
    QUERY_HEADS,
    check_output,
    make_case,
)
from experimental.gmm_310p_ascendc.bench_decode_graph import router_forward, set_router_inputs
from experimental.gmm_310p_ascendc.bench_moe_chain import make_weights
from experimental.replayssm_sd_310p_ascendc.reference import (
    CACHE,
    compact_reference,
    fp16_error,
    make_capacity_case,
    verify_reference,
)
from vllm_ascend._310p.attention.attention_mask import AttentionMaskBuilder310, is_compressed_mask_supported
from vllm_ascend._310p.attention.attention_v1 import MASK_TYPE_NORM_COMPRESS_PAGED_ATTENTION
from vllm_ascend._310p.ops.prefill_gmm import EXPERTS, TOP_K
from vllm_ascend._310p.ops.replayssm_sd import replayssm_sd_310p_decode

BATCH = 64
DRAFT_TOKENS = 5
ROWS = BATCH * (DRAFT_TOKENS + 1)
GDN_LAYERS = 3
VARIANTS = {"baseline": (False, False), "moe": (True, False), "verify": (False, True), "combined": (True, True)}


def build_attention(device):
    lengths, contexts = CASES["verify_b64_k5"]
    page, max_len = 64, 4096
    query_cpu, (keys, values), table, starts, logical_kv = make_case(lengths, contexts, page, max_len, device)
    scale = HEAD_DIM**-0.5
    query = query_cpu.to(device)
    output = torch.empty_like(query)
    AttentionMaskBuilder310(device, max_len)
    attention = partial(
        torch_npu._npu_paged_attention_splitfuse_v2,
        query=query,
        key_cache=keys,
        value_cache=values,
        mask=AttentionMaskBuilder310.get_compressed_splitfuse_mask(device),
        num_kv_heads=1,
        num_heads=QUERY_HEADS,
        scale_value=scale,
        out=output,
        mask_type=MASK_TYPE_NORM_COMPRESS_PAGED_ATTENTION,
        block_table=table,
        seq_len=torch.tensor(lengths, dtype=torch.int32),
        context_lens=torch.tensor(contexts, dtype=torch.int32, device=device),
    )
    attention()
    error = check_output(output.cpu(), query_cpu, starts, contexts, logical_kv, scale)
    return attention, output, error


def build_gdn(cpu, device):
    state = {name: tensor.to(device) for name, tensor in cpu.items() if name != "out"}
    layer = SimpleNamespace(
        kv_cache=(None, state["checkpoint"]),
        head_k_dim=state["k"].shape[-1],
        _replayssm_sd_verify_width=DRAFT_TOKENS + 1,
        _replayssm_sd_verify_variant=2,
        _replayssm_sd_compact_variant=4,
        _replayssm_sd_full_decode_variant=None,
        _replayssm_sd_verify_status=state["verify_status"],
        _replayssm_sd_compact_status=state["compact_status"],
        **{f"_replayssm_sd_{name}_ring": state[f"{name}_cache"] for name in ("d", "k", "g")},
    )
    metadata = SimpleNamespace(
        num_prefills=0,
        num_decodes=0,
        replayssm_sd_pack_indices=None,
        replayssm_sd_block_slots=state["slots"],
        **{f"replayssm_sd_{name}": state[name] for name in ("ring_slots", "positions", "bases", "lengths", "flush")},
    )
    inputs = tuple(state[name].flatten(0, 1).unsqueeze(0) for name in ("q", "k", "v", "g", "beta"))
    return layer, metadata, inputs, state


def run(args, report, device):
    cpu = make_capacity_case(DRAFT_TOKENS, BATCH, "steady")
    expected = compact_reference(verify_reference(cpu))
    checkpoint_before = cpu["checkpoint"].to(device)
    gdn = [build_gdn(cpu, device) for _ in range(GDN_LAYERS)]
    attention, attention_out, attention_error = build_attention(device)
    # Each layer has its own weight buffers and routing inputs.
    moe = []
    for _ in range(GDN_LAYERS + 1):
        weights = (make_weights(512, 2048, device), make_weights(2048, 256, device))
        inputs = torch.empty((ROWS, 2048), dtype=torch.float16, device=device)
        logits = torch.empty((ROWS, EXPERTS), dtype=torch.float16, device=device)
        moe.append((inputs, logits, weights))

    def change_inputs(profile):
        for index, (inputs, logits, _) in enumerate(moe):
            set_router_inputs(inputs, logits, index, profile)

    def reset():
        for _, _, _, state in gdn:
            # Verify replaces the same candidate lanes. Compact reads only
            # the disjoint history lanes, so checkpoint is the mutable input.
            state["checkpoint"].copy_(checkpoint_before)

    def forward(opt_moe, opt_verify):
        router = "fp16" if opt_moe else "native"
        gdn_outputs = []
        moe_outputs = []
        for (layer, metadata, inputs, _), moe_args in zip(gdn, moe):
            layer._replayssm_sd_full_decode_variant = 5 if opt_verify else None
            gdn_outputs.append(replayssm_sd_310p_decode(layer, *inputs, metadata))
            moe_outputs.append(router_forward(*moe_args, router, opt_moe))
        attention()
        moe_outputs.append(router_forward(*moe[-1], router, opt_moe))
        return gdn_outputs, moe_outputs

    graphs = {}
    change_inputs("balanced")
    for name, variant in VARIANTS.items():
        print(f"capture {name}", flush=True)
        for _ in range(4):
            reset()
            forward(*variant)
        reset()
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            output = forward(*variant)
        graphs[name] = (graph, output)

    begin, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
    for profile in ("balanced", "skewed"):
        print(f"verify and time {profile}", flush=True)
        change_inputs(profile)
        results = {}
        native_moe = None
        for name, (graph, (gdn_outputs, moe_outputs)) in graphs.items():
            reset()
            _, eager_moe = forward(*VARIANTS[name])
            eager_moe = [(out.cpu(), ids.cpu(), probs.cpu()) for out, ids, probs in eager_moe]
            reset()
            for _, _, _, state in gdn:
                state["verify_status"].fill_(-1)
                state["compact_status"].fill_(-1)
            graph.replay()
            replay_moe = [(out.cpu(), ids.cpu(), probs.cpu()) for out, ids, probs in moe_outputs]
            for observed, eager in zip(replay_moe, eager_moe, strict=True):
                for actual, reference in zip(observed, eager, strict=True):
                    torch.testing.assert_close(actual, reference, rtol=0, atol=0)
            if native_moe is None:
                native_moe = replay_moe
            relative_l2 = []
            for (out, ids, _), (base, base_ids, _) in zip(replay_moe, native_moe, strict=True):
                torch.testing.assert_close(ids, base_ids, rtol=0, atol=0)
                relative_l2.append(float((out.float() - base.float()).norm() / base.float().norm().clamp_min(1e-12)))
            if max(relative_l2) > 0.01:
                raise AssertionError(f"{name}: MoE differs from native, relative L2 {relative_l2}")
            gdn_error = 0.0
            for output, (_, _, _, state) in zip(gdn_outputs, gdn, strict=True):
                gdn_error = max(gdn_error, fp16_error(output.cpu().view_as(expected["out"]), expected["out"])["max_abs"])
                for field in CACHE:
                    actual = state[field].cpu()
                    if field == "g_cache":
                        torch.testing.assert_close(actual, expected[field], rtol=0, atol=0, equal_nan=True)
                    else:
                        gdn_error = max(gdn_error, fp16_error(actual, expected[field])["max_abs"])
                for field in ("verify_status", "compact_status"):
                    torch.testing.assert_close(state[field].cpu(), expected[field], rtol=0, atol=0)
            results[name] = {"moe_max_relative_l2": max(relative_l2), "gdn_max_abs": gdn_error}
        if not bool(torch.isfinite(attention_out.cpu()).all()):
            raise AssertionError("Attention produced nonfinite values after capture")

        device_times = {name: [] for name in graphs}
        wall_times = {name: [] for name in graphs}
        for trial in range(args.repeats + 3):
            order = graphs if trial % 2 == 0 else reversed(graphs)
            for name in order:
                reset()
                torch.npu.synchronize()
                start = time.perf_counter_ns()
                begin.record()
                graphs[name][0].replay()
                end.record()
                end.synchronize()
                if trial >= 3:
                    wall_times[name].append((time.perf_counter_ns() - start) / 1e6)
                    device_times[name].append(begin.elapsed_time(end))
        for name in graphs:
            ordered = sorted(device_times[name])
            results[name].update(
                graph_event_p50_ms=statistics.median(ordered),
                graph_event_p90_ms=ordered[math.ceil(0.9 * args.repeats) - 1],
                graph_wall_p50_ms=statistics.median(wall_times[name]),
            )
        report["layouts"][profile] = results
    report["splitfuse_cpu_max_abs"] = attention_error


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gmm-library", type=Path, required=True)
    parser.add_argument("--replay-library", type=Path, required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=25)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    report = {
        "scope": "single-rank synthetic four-layer operator schedule",
        "batch": BATCH,
        "draft_tokens": DRAFT_TOKENS,
        "verify_rows": ROWS,
        "routed_rows_per_layer": ROWS * TOP_K,
        "gdn_layers": GDN_LAYERS,
        "attention_layers": 1,
        "moe_layers": GDN_LAYERS + 1,
        "history_rows": BATCH * 5 + BATCH // 2,
        "flush_rows": BATCH,
        "repeats": args.repeats,
        "torch": torch.__version__,
        "torch_npu": torch_npu.__version__,
        "layouts": {},
    }
    try:
        device = torch.device(f"npu:{args.device}")
        torch.set_num_threads(1)
        torch.manual_seed(310)
        torch.npu.set_device(device)
        torch.npu.set_compile_mode(jit_compile=False)
        report["device_name"] = torch.npu.get_device_name(device)
        if not is_compressed_mask_supported():
            raise RuntimeError("Compressed SplitFuse is required for this workload")
        for name in ("gmm_library", "replay_library"):
            library = getattr(args, name).resolve(strict=True)
            torch.ops.load_library(str(library))
            report[name] = str(library)
        run(args, report, device)
        report["status"] = "PASSED"
    except Exception:
        report.update(status="FAILED", traceback=traceback.format_exc())
        raise
    finally:
        args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
