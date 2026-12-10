# SPDX-License-Identifier: Apache-2.0
"""Compare the 310P chunk GDN's existing device offsets to shared CPU offsets."""

import argparse
import hashlib
import json
import math
import os
import statistics
import subprocess
import time
from importlib.metadata import version
from itertools import accumulate
from pathlib import Path
from types import SimpleNamespace

# Only the non-speculative query lengths enter chunk GDN. Speculative request
# counts label the mixed geometry used to select each workload.
CASES = {
    "tail": ([528], 63),
    "prefix": ([1536], 63),
    "three_tails": ([528, 528, 528], 61),
    "7600": ([2064, 2064, 2064, 1048], 60),
    "zero_suffix": ([1, 528, 0], 0),
}
ROUTES = ("device_int32", "shared_host_int64")


def summarize(samples):
    return {
        "p50_ms": statistics.median(samples),
        "p90_ms": sorted(samples)[math.ceil(len(samples) * 0.9) - 1],
        "samples_ms": samples,
    }


def sha256(tensor):
    return hashlib.sha256(memoryview(tensor.cpu().contiguous().numpy()).cast("B")).hexdigest()


def build_service_offsets(tokens, device, torch):
    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.kv_cache_interface import MambaSpec

    from vllm_ascend._310p.ops.fla.gdn_310 import _chunk_query_start_loc
    from vllm_ascend._310p.ops.gdn_attn_builder_310 import (
        GDNAttentionMetadataBuilder310,
    )
    from vllm_ascend.attention.utils import AscendCommonAttentionMetadata

    config = SimpleNamespace(
        additional_config={"prefill_gdn_flat_cat": True, "replayssm_sd": True},
        cache_config=SimpleNamespace(
            mamba_cache_mode="align", use_replayssm=False, replayssm_buffer_len=16, num_gpu_blocks=400
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=64, max_num_batched_tokens=8192, async_scheduling=False),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1, prefill_context_parallel_size=1),
        speculative_config=SimpleNamespace(method="dflash", num_speculative_tokens=5, parallel_drafting=True),
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY, max_cudagraph_capture_size=384
        ),
    )
    spec = MambaSpec(
        block_size=768,
        shapes=((6, 2560), (16, 128, 128)),
        dtypes=(torch.float16, torch.float16),
        mamba_cache_mode="align",
    )
    builder = GDNAttentionMetadataBuilder310(spec, ["gdn"], config, device)
    query_lens = [6] * 63 + [tokens]
    query_offsets = torch.tensor([0, *accumulate(query_lens)], dtype=torch.int32)
    prefix = {528: 3072, 1536: 1536}[tokens]
    context = torch.tensor([3600] * 63 + [prefix], dtype=torch.int32)
    seq_lens = context + torch.tensor(query_lens, dtype=torch.int32)
    common = AscendCommonAttentionMetadata(
        query_start_loc=query_offsets.to(device),
        query_start_loc_cpu=query_offsets,
        seq_lens=seq_lens.to(device),
        _seq_lens_cpu=seq_lens,
        seq_lens_cpu_upper_bound=seq_lens,
        _num_computed_tokens_cpu=context,
        num_reqs=64,
        num_actual_tokens=sum(query_lens),
        max_query_len=tokens,
        max_seq_len=3606,
        block_table_tensor=torch.arange(1, 385, device=device, dtype=torch.int32).reshape(64, 6),
        slot_mapping=torch.arange(sum(query_lens), dtype=torch.int64, device=device),
        causal=True,
        is_prefilling=torch.tensor([False] * 63 + [True]),
        replayssm_decode_base_cpu=torch.full((64,), 3600, dtype=torch.int32),
        replayssm_sd_ring_slots_cpu=torch.arange(1, 65, dtype=torch.int32),
    )

    def build():
        return builder.build(
            0,
            common,
            num_accepted_tokens=torch.ones(64, device=device, dtype=torch.int32),
            num_decode_draft_tokens_cpu=torch.tensor([5] * 63 + [-1], dtype=torch.int32),
        )

    metadata = build()
    device_offsets = metadata.non_spec_query_start_loc
    host_offsets = _chunk_query_start_loc(metadata, True)
    assert device_offsets.device == device and host_offsets.device.type == "cpu"
    assert host_offsets.dtype == torch.int64 and host_offsets.tolist() == [0, tokens]
    assert _chunk_query_start_loc(metadata, False) is device_offsets
    config.additional_config["prefill_gdn_flat_cat"] = False
    opt_out = build()
    assert _chunk_query_start_loc(opt_out, True) is opt_out.non_spec_query_start_loc
    assert host_offsets.tolist() == [0, tokens]
    return dict(zip(ROUTES, (device_offsets, host_offsets)))


def run_case(args, case, device, torch, chunk, inputs, error_metrics):
    lengths, spec_count = CASES[case]
    tokens = sum(lengths)
    tensors = inputs(1, tokens, 8, 128, device, seed=311)
    generator = torch.Generator().manual_seed(312)
    state = (0.02 * torch.randn((len(lengths), 16, 128, 128), generator=generator)).half().to(device)
    offsets_cpu = torch.tensor([0, *accumulate(lengths)], dtype=torch.int32)
    if args.replay_library is not None and case in ("tail", "prefix"):
        offsets = build_service_offsets(tokens, device, torch)
    else:
        offsets = dict(zip(ROUTES, (offsets_cpu.to(device), offsets_cpu.to(torch.int64))))
    cu_padded = [0, *accumulate((length + 63) // 64 * 64 for length in lengths)]
    ho_ops = chunk._select_chunk_ho_ops(torch.ops._C_ascend, 128, 128, state, cu_padded)
    ho_names = [op.__name__ for op in ho_ops]
    if case != "zero_suffix" and ho_names != ["chunk_gated_delta_rule_fwd_h", "chunk_fwd_o"]:
        raise RuntimeError(f"{case} resolved {ho_names}, expected the service's legacy H/O pair")

    def call(route):
        return chunk.chunk_gated_delta_rule_310(
            *tensors,
            initial_state=state,
            output_final_state=True,
            cu_seqlens=offsets[route],
            use_qk_l2norm_in_kernel=True,
            flat_varlen_padding=True,
        )

    state_sha = sha256(state)
    baseline = tuple(t.cpu() for t in call(ROUTES[0]))
    candidate = tuple(t.cpu() for t in call(ROUTES[1]))
    precision = {}
    for name, old, new in zip(("output", "checkpoint"), baseline, candidate):
        metrics = error_metrics(new, old)
        metrics["bitwise"] = sha256(old) == sha256(new)
        if metrics["max_abs"] is None or not metrics["bitwise"]:
            raise AssertionError(f"{case} {name} failed: {metrics}")
        precision[name] = metrics
    if sha256(state) != state_sha:
        raise AssertionError(f"{case} modified initial checkpoint")
    for route in ROUTES:
        if not torch.equal(offsets_cpu, offsets[route].cpu().to(torch.int32)):
            raise AssertionError(f"{case} modified {route} offsets")
    del baseline, candidate

    timing = {}
    if case != "zero_suffix":
        lhs = torch.ones((1024, 2048), dtype=torch.float16, device=device)
        rhs = torch.ones((2048, 1024), dtype=torch.float16, device=device)
        scratch = torch.empty((1024, 1024), dtype=torch.float16, device=device)
        start, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
        for queued in sorted({0, args.queued_matmul}):
            samples = {
                route: {metric: [] for metric in ("host_submit", "chunk_submit", "wall", "event")} for route in ROUTES
            }
            for iteration in range(args.warmup + args.repeats):
                order = ROUTES if iteration % 2 == 0 else tuple(reversed(ROUTES))
                for route in order:
                    torch.npu.synchronize()
                    begin = time.perf_counter_ns()
                    start.record()
                    chunk_submit_ns = 0
                    for _ in range(args.layers):
                        for _ in range(queued):
                            torch.mm(lhs, rhs, out=scratch)
                        submit_begin = time.perf_counter_ns()
                        output = call(route)
                        chunk_submit_ns += time.perf_counter_ns() - submit_begin
                    submitted = time.perf_counter_ns()
                    end.record()
                    torch.npu.synchronize()
                    finished = time.perf_counter_ns()
                    del output
                    if iteration >= args.warmup:
                        samples[route]["host_submit"].append((submitted - begin) / 1e6)
                        samples[route]["chunk_submit"].append(chunk_submit_ns / 1e6)
                        samples[route]["wall"].append((finished - begin) / 1e6)
                        samples[route]["event"].append(start.elapsed_time(end))
            timing[str(queued)] = {
                route: {key: summarize(values) for key, values in measures.items()}
                for route, measures in samples.items()
            }
    return {
        "case": case,
        "prefill_lengths": lengths,
        "spec_requests": spec_count,
        "draft_k": 5,
        "labelled_total_rows": tokens + 6 * spec_count,
        "cu_cpu": offsets_cpu.tolist(),
        "ho_ops": ho_names,
        "precision": precision,
        "timing_by_queued_matmul_per_layer": timing,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--cases", nargs="+", choices=tuple(CASES), default=("tail", "prefix", "three_tails"))
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--queued-matmul", type=int, default=1)
    parser.add_argument("--wy-library", type=Path, required=True)
    parser.add_argument("--replay-library", type=Path, help="Use the real ReplaySSM metadata builder for tail/prefix")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.repeats, args.layers) <= 0 or min(args.warmup, args.queued_matmul) < 0:
        parser.error("repeats and layers must be positive and warmup and queued matmuls must be nonnegative")
    if os.environ.get("VLLM_ASCEND_310P_PREFILL_LEGACY_GDN_HO") != "1":
        parser.error("set VLLM_ASCEND_310P_PREFILL_LEGACY_GDN_HO=1 to match the service")

    import torch
    import torch_npu  # noqa: F401

    from experimental.chunk_gdr_310p_ascendc.smoke import error_metrics, inputs
    from vllm_ascend._310p.operator_libraries import operators_registered
    from vllm_ascend._310p.ops.fla import chunk_gated_delta_rule as chunk
    from vllm_ascend.utils import enable_custom_op

    device = torch.device(f"npu:{args.device}")
    torch.npu.set_device(device)
    torch.npu.set_compile_mode(jit_compile=False)
    if not enable_custom_op():
        raise RuntimeError("The stock Ascend custom operators are required")
    library = args.wy_library.resolve(strict=True)
    if not library.is_file():
        raise ValueError(f"The WY library must be a file: {library}")
    torch.ops.load_library(str(library))
    if not operators_registered("replayssm_310p_compute_wy", "prepare"):
        raise RuntimeError(f"WY operator did not register after loading {library}")
    if args.replay_library is not None:
        torch.ops.load_library(str(args.replay_library.resolve(strict=True)))
    revision = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    result = {
        "status": "RUNNING",
        "device": torch.npu.get_device_name(device),
        "commit": revision.stdout.strip() if revision.returncode == 0 else None,
        "chunk_source_sha256": hashlib.sha256(Path(chunk.__file__).read_bytes()).hexdigest(),
        "wy_library": str(library),
        "wy_sha256": hashlib.sha256(library.read_bytes()).hexdigest(),
        "service_metadata_reader": args.replay_library is not None,
        "stack": {package: version(package) for package in ("torch", "torch-npu", "vllm", "vllm-ascend")},
        "ascend_home": os.environ.get("ASCEND_HOME_PATH"),
        "warmup": args.warmup,
        "repeats": args.repeats,
        "layers": args.layers,
        "cases": [],
    }

    def write():
        args.output.write_text(json.dumps(result, indent=2) + "\n")

    try:
        with torch.inference_mode():
            for case in args.cases:
                print(f"[GDN host offsets] {case}", flush=True)
                result["cases"].append(run_case(args, case, device, torch, chunk, inputs, error_metrics))
                write()
        result["status"] = "PASSED"
    except Exception as exc:
        result.update(status="FAILED", error=repr(exc))
        raise
    finally:
        write()


if __name__ == "__main__":
    main()
