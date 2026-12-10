# SPDX-License-Identifier: Apache-2.0
"""Check the two-call SplitFuse dispatch through the 310P attention adapter."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch_npu
from vllm.config import CUDAGraphMode
from vllm.forward_context import override_forward_context

from experimental.dflash_310p_ascendc.bench_target_attention import HEAD_DIM, QUERY_HEADS, check_output, make_case
from experimental.dflash_310p_ascendc.bench_underfilled_target_attention import (
    PAGE,
    TABLE_COLUMNS,
    mixed_case,
    pair_timings,
)
from vllm_ascend._310p.attention import attention_v1 as a
from vllm_ascend._310p.attention.metadata_builder import set_query_lens_cpu
from vllm_ascend._310p.attention.splitfuse_prefill import prefill_schedule_groups
from vllm_ascend.attention import attention_v1 as base

CASES = ((528, 3072), (1536, 1536))
SENTINEL = -79.875


def run_case(device, prefill, prefix, args):
    case = mixed_case(prefill, prefix)
    lengths, contexts = case.lengths, case.contexts
    tokens = sum(lengths)
    padded = (tokens + 15) // 16 * 16
    query_cpu, (keys, values), table_device, starts, logical_kv = make_case(
        lengths, contexts, PAGE, PAGE * TABLE_COLUMNS, device, shared_prefix=1536
    )
    table = table_device.cpu().tolist()
    metadata = a.AscendMetadata(
        attn_state=a.AscendAttentionState.ChunkedPrefill,
        num_actual_tokens=tokens,
        num_prefills=1,
        seq_lens=torch.tensor(contexts, dtype=torch.int32, device=device),
        seq_lens_list=list(contexts),
        block_tables=table_device,
        causal=True,
    )
    set_query_lens_cpu(metadata, torch.tensor(lengths, dtype=torch.int32))
    impl = object.__new__(a.AscendAttentionBackendImpl310)
    impl.support_compressed_mask = True
    impl.head_size, impl.num_heads, impl.num_kv_heads = HEAD_DIM, QUERY_HEADS, 1
    impl.sliding_window = impl.sinks = impl.kv_sharing_target_layer_name = None
    impl.key_cache, impl.value_cache, impl.scale = keys, values, HEAD_DIM**-0.5
    impl.pcp_enabled = impl.is_kv_producer = impl.use_bnsd_kv_cache = False
    impl.attn_type = base.AttentionType.DECODER
    config = SimpleNamespace(prefill_splitfuse_query_split=False)
    scope = SimpleNamespace(
        attn_metadata={"target": metadata}, is_draft_model=False, cudagraph_runtime_mode=CUDAGraphMode.NONE
    )

    def buffers(front):
        host = torch.full((front + padded + 2, QUERY_HEADS, HEAD_DIM), SENTINEL, dtype=torch.float16)
        out = host.to(device)
        host[front : front + tokens].copy_(query_cpu)
        query = host.to(device)
        return query[front : front + padded], out[front : front + padded], out

    def clear_scope():
        scope.splitfuse_two_call_schedules = {}
        scope.splitfuse_two_call_layers = {}

    def apply(q, out, enabled, *, cold=False):
        config.prefill_splitfuse_query_split = enabled
        if cold:
            clear_scope()
        return impl.forward_chunked_prefill_310(q, metadata, out)

    def assert_tail(out, front):
        data = out.cpu()
        assert bool((data[:front] == SENTINEL).all())
        assert bool((data[front + tokens :] == SENTINEL).all())
        return data[front : front + tokens]

    offsets = []
    with override_forward_context(scope), patch.object(a, "get_ascend_config", return_value=config):
        for front in (0, 2):
            query, output, backing = buffers(front)
            assert apply(query, output, False, cold=True) is output
            expected = assert_tail(backing, front)
            assert apply(query, output, True, cold=True) is output
            candidate = assert_tail(backing, front)
            assert torch.equal(candidate.view(torch.int16), expected.view(torch.int16))
            groups = prefill_schedule_groups(scope)
            assert groups == [{"layers": 1, "columns": 72, "segments": 0, "two_call_layers": 1}], groups
            offsets.append(
                {
                    "parent_query_storage_offset": query.storage_offset(),
                    "parent_output_storage_offset": output.storage_offset(),
                    "tail_unchanged": True,
                    "bitwise_equal": True,
                    "groups": groups,
                }
            )
            if not front:
                original_query, original_output = query, output
                max_abs = check_output(candidate, query_cpu, starts, contexts, logical_kv, impl.scale)

        q, out = original_query, original_output
        apply(q, out, False, cold=True)
        full = out[:tokens].cpu()
        scope.cudagraph_runtime_mode = CUDAGraphMode.FULL
        apply(q, out, True, cold=True)
        assert not scope.splitfuse_two_call_layers
        assert torch.equal(out[:tokens].cpu().view(torch.int16), full.view(torch.int16))
        scope.cudagraph_runtime_mode = CUDAGraphMode.NONE
        metadata.num_prefills = 2
        apply(q, out, True, cold=True)
        assert not scope.splitfuse_two_call_layers
        assert torch.equal(out[:tokens].cpu().view(torch.int16), full.view(torch.int16))
        metadata.num_prefills = 1

        slots = []
        for row, (length, context) in enumerate(zip(lengths, contexts, strict=True)):
            for position in range(context - length, context):
                physical = table[row][position // PAGE]
                slots.append(physical * PAGE + position % PAGE)
        metadata.slot_mapping = torch.tensor(slots, dtype=torch.int32, device=device)
        key, value = (
            torch.cat([tensor[-length:] for tensor, length in zip(items, lengths, strict=True)]).unsqueeze(1).to(device)
            for items in zip(*logical_kv, strict=True)
        )
        layer = SimpleNamespace(layer_name="target", _k_scale_float=1.0, _v_scale_float=1.0)
        apply(q, out, True, cold=True)
        with patch.object(
            base.DeviceOperator, "reshape_and_cache", wraps=base.DeviceOperator.reshape_and_cache
        ) as write:
            impl.forward(layer, q, key, value, (keys, values), metadata, out)
            assert write.call_count == 1
        assert torch.equal(out[:tokens].cpu().view(torch.int16), full.view(torch.int16))

        timings = pair_timings(
            torch,
            {
                "native": lambda: apply(q, out, False),
                "two_call_cold": lambda: apply(q, out, True, cold=True),
                "two_call_warm": lambda: apply(q, out, True),
            },
            args.warmup,
            args.repeats,
        )
    return {
        "target_rows": tokens,
        "prefill_rows": prefill,
        "cached_prefix": prefix,
        "padded_rows": padded,
        "offset_checks": offsets,
        "fallback_graph": True,
        "fallback_prefill_count": True,
        "kv_write_calls": 1,
        "fp32_sample_max_abs": max_abs,
        "timings": timings,
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.warmup < 0 or args.repeats < 1:
        parser.error("Expected nonnegative warmup and at least one repeat")
    torch.set_num_threads(1)
    device = torch.device(f"npu:{args.device}")
    torch.npu.set_device(device)
    a.AttentionMaskBuilder310(device, TABLE_COLUMNS * PAGE)
    report = {
        "status": "IN_PROGRESS",
        "warmup": args.warmup,
        "repeats": args.repeats,
        "hardware": torch.npu.get_device_name(device),
        "torch": torch.__version__,
        "torch_npu": torch_npu.__version__,
        "cases": [],
    }
    for prefill, prefix in CASES:
        print(f"Checking {378 + prefill} active rows", flush=True)
        result = run_case(device, prefill, prefix, args)
        report["cases"].append(result)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(result), flush=True)
    report["status"] = "PASSED"
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
