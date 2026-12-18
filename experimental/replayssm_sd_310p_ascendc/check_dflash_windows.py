# SPDX-License-Identifier: Apache-2.0
"""Check packaged 310P ReplaySSM cursor and serving adapter at every draft width."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch
import torch_npu
from reference import CACHE, DIM, HISTORY, RING, compact_reference, cursor_reference, fp16_error, make_case
from reference import verify_reference

from vllm_ascend._310p.ops.replayssm_sd import (
    load_replayssm_sd_310p_ops,
    replay_token_gather,
    replayssm_sd_310p_decode,
    replayssm_sd_310p_dispatch,
)
from vllm_ascend.ops.replayssm.cache import replayssm_sd_pack_indices


def aligned_cpu_copy(values, device):
    # Cursor updates complete 32-byte blocks, like the serving adapter's metadata buffers.
    count = values.numel()
    per_block = 32 // values.element_size()
    storage = torch.zeros(((count + per_block - 1) // per_block) * per_block, dtype=values.dtype)
    storage[:count].copy_(values)
    return storage.to(device)[:count]


def check_cursor(k, device):
    logical_width = k + 1
    inputs = (
        torch.tensor([0, 7, 16, 13], dtype=torch.int32),
        torch.tensor([0, 29, 30, 4], dtype=torch.int32),
        torch.tensor([0, 0, 1, 1], dtype=torch.int8),
        torch.tensor([logical_width, logical_width, 1, 0], dtype=torch.int32),
        torch.tensor([1, 2, 3, 0], dtype=torch.int32),
        torch.tensor([0, 0, 1, 0], dtype=torch.int8),
    )
    expected = cursor_reference(*inputs, logical_width)
    args = [aligned_cpu_copy(tensor, device) for tensor in inputs]
    status = aligned_cpu_copy(torch.full_like(inputs[3], -1), device)
    torch.ops.replayssm_sd_310p.cursor_(*args, status, HISTORY, logical_width, RING)
    for actual, reference in zip([*args[:3], status], expected):
        torch.testing.assert_close(actual.cpu(), reference, rtol=0, atol=0)
    return args[2].cpu().tolist()


def check_adapter(k, device, *, ragged, graph):
    spec = SimpleNamespace(method="dflash", num_speculative_tokens=k)
    width, verify_variant, compact_variant = replayssm_sd_310p_dispatch(spec)
    logical_width = k + 1
    cpu = make_case(mtp=width - 1, batch=3, pos=9, base=29, tile_v=64, padding=ragged)
    lengths = [logical_width, max(1, logical_width - 2), 0] if ragged else [logical_width] * 3
    cpu["lengths"].copy_(torch.tensor(lengths))
    cpu["flush"][0] = 1
    active_lengths = torch.tensor([length for length in lengths if length], dtype=torch.int64)
    pack = replayssm_sd_pack_indices(active_lengths, logical_width, width)
    case = {
        name: aligned_cpu_copy(tensor, device) if tensor.ndim == 1 else tensor.to(device)
        for name, tensor in cpu.items()
    }
    dense_inputs = [
        cpu[name].flatten(0, 1).index_select(0, pack).unsqueeze(0).to(device)
        for name in ("q", "k", "v", "g", "beta")
    ]
    layer = SimpleNamespace(
        head_k_dim=DIM,
        kv_cache=(None, case["checkpoint"]),
        _replayssm_sd_verify_width=width,
        _replayssm_sd_verify_variant=verify_variant,
        _replayssm_sd_compact_variant=compact_variant,
        _replayssm_sd_full_decode_variant=5 if k == 5 else None,
        _replayssm_sd_verify_status=case["verify_status"],
        _replayssm_sd_compact_status=case["compact_status"],
        **{f"_replayssm_sd_{key}_ring": case[f"{key}_cache"] for key in ("d", "k", "g")},
    )
    metadata = SimpleNamespace(
        replayssm_sd_block_slots=case["slots"],
        replayssm_sd_ring_slots=case["ring_slots"],
        replayssm_sd_positions=case["positions"],
        replayssm_sd_bases=case["bases"],
        replayssm_sd_lengths=case["lengths"],
        replayssm_sd_flush=case["flush"],
        replayssm_sd_pack_indices=pack.to(device),
        replayssm_sd_token_gather=replay_token_gather(pack, len(lengths), width).to(device),
        num_prefills=int(ragged),
        num_decodes=0,
    )
    if graph:
        # Warm up outside capture and put the exact same input state back before replay.
        replayssm_sd_310p_decode(layer, *dense_inputs, metadata)
        torch.npu.synchronize()
        captured = torch.npu.NPUGraph()
        with torch.npu.graph(captured):
            output = replayssm_sd_310p_decode(layer, *dense_inputs, metadata)
        for name in CACHE:
            case[name].copy_(cpu[name])
        captured.replay()
    else:
        output = replayssm_sd_310p_decode(layer, *dense_inputs, metadata)

    expected = compact_reference(verify_reference(cpu))
    reference_out = expected["out"].flatten(0, 1).index_select(0, pack).unsqueeze(0)
    errors = {"output": fp16_error(output.cpu(), reference_out)}
    for name in ("checkpoint", "d_cache"):
        errors[name] = fp16_error(case[name].cpu(), expected[name])
    for name in ("k_cache", "g_cache", "verify_status", "compact_status"):
        torch.testing.assert_close(case[name].cpu(), expected[name], rtol=0, atol=0, equal_nan=True)
    assert all(error["matched_ratio"] == 1.0 for error in errors.values())
    return {
        "draft_tokens": k,
        "physical_width": width,
        "ragged": ragged,
        "graph": graph,
        "logical_lengths": lengths,
        "verify_variant": verify_variant,
        "compact_variant": compact_variant,
        "flushed_rows": int(cpu["flush"].sum()),
        "errors": errors,
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    device = torch.device("npu:0")
    torch.npu.set_device(device)
    torch.npu.set_compile_mode(jit_compile=False)
    load_replayssm_sd_310p_ops()
    report = {"device": torch.npu.get_device_name(0), "torch_npu": torch_npu.__version__, "cases": [], "cursor": {}}
    for k in range(1, 8):
        print(f"K={k} cursor", flush=True)
        report["cursor"][k] = check_cursor(k, device)
        print(f"K={k} eager with padding", flush=True)
        report["cases"].append(check_adapter(k, device, ragged=True, graph=False))
        print(f"K={k} ACLGraph", flush=True)
        report["cases"].append(check_adapter(k, device, ragged=False, graph=True))
        print(f"K={k} eager and ACLGraph checks passed", flush=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
