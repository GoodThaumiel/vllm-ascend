# SPDX-License-Identifier: Apache-2.0
"""Compare real 310P SplitFuse adapters for underfilled mixed batches."""

import argparse
import json
import math
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from types import SimpleNamespace
from unittest.mock import patch


PAGE = 64
TABLE_COLUMNS = 72
MAX_CONTEXT = 4200
VERIFY_ROWS = 63
VERIFY_WIDTH = 6


@dataclass(frozen=True)
class Case:
    name: str
    lengths: tuple[int, ...]
    contexts: tuple[int, ...]
    shared_prefix: int
    should_split: bool = True


def mixed_case(prefill_length, prefix):
    name = f"mixed{VERIFY_ROWS * VERIFY_WIDTH + prefill_length}_prefix{prefix}"
    lengths = (VERIFY_WIDTH,) * VERIFY_ROWS + (prefill_length,)
    contexts = tuple(3606 + (47 * row) % 580 for row in range(VERIFY_ROWS)) + (prefix + prefill_length,)
    return Case(name, lengths, contexts, prefix)


def build_cases():
    cases = [mixed_case(2064, 768), mixed_case(2064, 1536), mixed_case(2832, 768)]
    for name, lengths in (("prefix6144", (1536, 1472, 1536, 1600)), ("prefix8192", (2064, 2064, 2064, 2000))):
        cases.append(Case(name, lengths, tuple(1536 + n for n in lengths), 1536))
    mixed = cases[1]
    cases.extend((
        Case("fallback_prefill_first", mixed.lengths[-1:] + mixed.lengths[:-1],
             mixed.contexts[-1:] + mixed.contexts[:-1], 1536, should_split=False),
        Case("fallback_prefix1024", mixed.lengths, mixed.contexts[:-1] + (1024 + mixed.lengths[-1],), 1024,
             should_split=False),
        Case("fallback_pure2442", (2442,), (2442 + 1536,), 1536, should_split=False),
    ))
    return {case.name: case for case in cases}


def expected_schedule(case):
    if not 0 <= case.shared_prefix < MAX_CONTEXT or case.shared_prefix % PAGE:
        raise ValueError("Shared prefix must be within context and use whole physical pages")
    if len(case.lengths) != len(case.contexts):
        raise ValueError("Each query length needs a matching context length")
    schedule_lens, schedule_contexts = [], []
    for length, context in zip(case.lengths, case.contexts):
        prefix = context - length
        if length <= 0 or not case.shared_prefix <= prefix <= context <= MAX_CONTEXT:
            raise ValueError(f"Invalid query/context {length}/{context} for {case.name}")
        if length > PAGE and prefix % PAGE:
            raise ValueError("Long queries must start at a page boundary")
        for start in range(0, length, PAGE):
            end = min(length, start + PAGE)
            schedule_lens.append(end - start)
            schedule_contexts.append(prefix + end)
    if not len(case.lengths) < len(schedule_lens) <= 192 or sum(case.lengths) != sum(schedule_lens):
        raise ValueError("Segmented schedule must preserve all rows and stay within 192 descriptors")
    return schedule_lens, schedule_contexts


def pair_timings(torch, calls, warmup, repeats):
    names = tuple(calls)
    for _ in range(warmup):
        for call in calls.values():
            call()
    torch.npu.synchronize()
    begin = torch.npu.Event(enable_timing=True)
    end = torch.npu.Event(enable_timing=True)
    samples = {name: {metric: [] for metric in ("wall", "device")} for name in names}
    for repetition in range(repeats):
        for name in names if repetition % 2 == 0 else reversed(names):
            start_ns = time.perf_counter_ns()
            begin.record()
            calls[name]()
            end.record()
            end.synchronize()
            samples[name]["wall"].append((time.perf_counter_ns() - start_ns) / 1_000_000)
            samples[name]["device"].append(begin.elapsed_time(end))
    return {
        name: {metric: {"p50_ms": median(values), "p90_ms": sorted(values)[math.ceil(repeats * 0.9) - 1]}
               for metric, values in timings.items()}
        for name, timings in samples.items()
    }


def run_device(cases, args, report):
    import torch
    import torch_npu
    from vllm.forward_context import override_forward_context

    from experimental.dflash_310p_ascendc.bench_target_attention import HEAD_DIM, QUERY_HEADS, check_output, make_case
    from vllm_ascend._310p.attention import attention_v1
    from vllm_ascend._310p.attention.attention_mask import AttentionMaskBuilder310, is_compressed_mask_supported
    from vllm_ascend._310p.attention.metadata_builder import get_query_lens_cpu, set_query_lens_cpu

    torch.set_num_threads(1)
    device = torch.device(f"npu:{args.device}")
    torch.npu.set_device(device)
    torch.npu.set_compile_mode(jit_compile=False)
    report.update(device=torch.npu.get_device_name(device), torch=torch.__version__, torch_npu=torch_npu.__version__)
    if not is_compressed_mask_supported():
        raise RuntimeError("Compressed SplitFuse v2 is unavailable in this runtime")
    AttentionMaskBuilder310(device, PAGE * TABLE_COLUMNS)

    def run_one(case):
        expected_lens, expected_contexts = expected_schedule(case)
        query_cpu, (keys, values), table, starts, logical_kv = make_case(
            case.lengths, case.contexts, PAGE, PAGE * TABLE_COLUMNS, device, shared_prefix=case.shared_prefix
        )
        query = query_cpu.to(device)
        query_lens = torch.tensor(case.lengths, dtype=torch.int32)
        seq_lens = torch.tensor(case.contexts, dtype=torch.int32, device=device)
        output = torch.full_like(query, float("nan"))
        adapter = object.__new__(attention_v1.AscendAttentionBackendImpl310)
        adapter.support_compressed_mask = True
        adapter.head_size, adapter.num_heads, adapter.num_kv_heads = HEAD_DIM, QUERY_HEADS, 1
        adapter.sliding_window = adapter.sinks = None
        adapter.scale = HEAD_DIM**-0.5
        adapter.key_cache, adapter.value_cache = keys, values
        metadata = attention_v1.AscendMetadata(
            attn_state=attention_v1.AscendAttentionState.ChunkedPrefill,
            num_actual_tokens=sum(case.lengths),
            num_prefills=sum(length > PAGE for length in case.lengths),
            seq_lens=seq_lens,
            seq_lens_list=list(case.contexts),
            block_tables=table,
            causal=True,
        )
        set_query_lens_cpu(metadata, query_lens)
        config = SimpleNamespace(prefill_splitfuse_query_split=False)
        context = SimpleNamespace(is_draft_model=False, attn_metadata={"target": metadata}, splitfuse_prefill_schedules={})

        def native():
            config.prefill_splitfuse_query_split = False
            adapter.forward_chunked_prefill_310(query, metadata, output)

        def warm():
            config.prefill_splitfuse_query_split = True
            adapter.forward_chunked_prefill_310(query, metadata, output)

        def cold():
            context.splitfuse_prefill_schedules.clear()
            warm()

        with override_forward_context(context), patch.object(attention_v1, "get_ascend_config", return_value=config):
            native()
            reference = output.cpu()
            native_error = check_output(reference, query_cpu, starts, case.contexts, logical_kv, adapter.scale)
            output.fill_(float("nan"))
            warm()
            schedule = context.splitfuse_prefill_schedules.get(id(metadata))
            hit = schedule is not None
            if hit != case.should_split:
                raise AssertionError(f"Unexpected split dispatch for {case.name}: {hit}")
            if schedule is not None and (
                schedule.query_lens.tolist() != expected_lens or schedule.context_lens.cpu().tolist() != expected_contexts
            ):
                raise AssertionError("Production schedule differs from the CPU segment contract")
            if metadata.block_tables is not table or metadata.seq_lens is not seq_lens:
                raise AssertionError("The original metadata shared with KV writers was replaced")
            if get_query_lens_cpu(metadata) is not query_lens:
                raise AssertionError("The original host query lengths were replaced")
            candidate = output.cpu()
            if not torch.isfinite(reference).all() or not torch.isfinite(candidate).all():
                raise AssertionError("SplitFuse left nonfinite values in its output")
            candidate_error = check_output(candidate, query_cpu, starts, case.contexts, logical_kv, adapter.scale)
            exact = torch.equal(candidate.view(torch.int16), reference.view(torch.int16))
            result = {
                "case": case.name, "query_rows": sum(case.lengths), "shared_prefix": case.shared_prefix,
                "query_lens": case.lengths, "context_lens": case.contexts, "table_shape": list(table.shape),
                "segments": len(expected_lens) if hit else 0, "bitwise_equal": exact,
                "native_fp32_oracle_max_abs": native_error, "segmented_fp32_oracle_max_abs": candidate_error,
                "split_dispatched": hit,
            }
            if exact and hit:
                result["timings"] = pair_timings(torch, {"native": native, "warm": warm, "cold": cold},
                                                 args.warmup, args.repeats)
            elif not exact:
                result["max_abs_vs_native"] = (candidate.float() - reference.float()).abs().max().item()
            return result

    with torch.inference_mode():
        for case in cases:
            result = run_one(case)
            report["cases"].append(result)
            print(json.dumps(result), flush=True)
    report["status"] = "PASSED" if all(case["bitwise_equal"] for case in report["cases"]) else "FAILED"


def main():
    cases = build_cases()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+", choices=cases, default=tuple(cases))
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--source-commit")
    parser.add_argument("--cpu-only", action="store_true")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.warmup < 0 or args.repeats < 1:
        parser.error("Warmup must be nonnegative and repeats must be positive")
    selected = [cases[name] for name in args.cases]
    report = {"source_commit": args.source_commit, "table_columns": TABLE_COLUMNS, "context_limit": MAX_CONTEXT,
              "warmup": args.warmup, "repeats": args.repeats, "cpu_only": args.cpu_only, "cases": []}
    try:
        if args.cpu_only:
            for case in selected:
                query_lens, context_lens = expected_schedule(case)
                report["cases"].append({"case": case.name, "query_rows": sum(case.lengths),
                                        "segments": len(query_lens), "max_context": max(context_lens)})
            report["status"] = "PASSED"
        else:
            run_device(selected, args, report)
    except Exception:
        report.update(status="FAILED", traceback=traceback.format_exc())
        raise
    finally:
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if report["status"] == "FAILED":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
