# SPDX-License-Identifier: Apache-2.0
"""Profile the production mixed Draft ID handoff with synthetic NPU forwards."""

import argparse
import json
import statistics
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path
from time import perf_counter_ns
from types import SimpleNamespace

import numpy as np
import torch
import torch_npu
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.utils import CpuGpuBuffer

from vllm_ascend._310p.model_runner_310p import NPUModelRunner310
from vllm_ascend.patch.platform.patch_pp_mtp import _publish_inline_dflash_slots


@contextmanager
def stage(profile, label, measurements):
    marker = torch_npu.npu.mstx.range_start(label) if profile else None
    start = perf_counter_ns()
    try:
        yield
    finally:
        measurements[label.rsplit("/", 1)[1]] = (perf_counter_ns() - start) / 1000
        if marker is not None:
            torch_npu.npu.mstx.range_end(marker)


def check_patch_graph(device):
    candidates = torch.tensor([23, -2, 2**32 + 7, 81, 22, 45, 93, 112], dtype=torch.int64, device=device)
    descriptors = torch.full((3, 16), -1, dtype=torch.int32)
    descriptors[:, 0] = torch.tensor([8, 24, 64])
    descriptors[0, 2:5] = torch.tensor([0, 1, 2])
    descriptors[1, 1] = 7
    descriptors[2, 8] = 3
    tiles = descriptors.to(device)
    base = torch.arange(80, dtype=torch.int32, device=device) + 200
    ids = base.clone()

    def patch():
        torch.ops.dflash_310p.patch_draft_ids_(candidates, tiles, ids, 3)

    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        patch()
    for offset in (0, 17):
        data = torch.tensor([23 + offset, -2, 2**32 + 7, 81 + offset, 22, 45, 93, 112 + offset])
        candidates.copy_(data)
        ids.copy_(base)
        graph.replay()
        expected = base.cpu()
        expected[[9, 10, 11, 24, 71]] = torch.tensor([23 + offset, 0, 0, 112 + offset, 81 + offset],
                                                   dtype=torch.int32)
        torch.testing.assert_close(ids.cpu(), expected, atol=0, rtol=0)


def run(args):
    device = torch.device(f"npu:{args.device}")
    torch.npu.set_device(device)
    torch.npu.set_compile_mode(jit_compile=False)
    if args.library is not None:
        torch.ops.load_library(str(args.library.resolve(strict=True)))
        check_patch_graph(device)
    batch, k = 64, 5
    request_ids = [f"r{i}" for i in range(batch)]
    prefill_ids = {"r0", "r5", "r11", "r17"}
    kept = [rid for rid in reversed(request_ids) if rid not in {"r3", "r10"}]
    next_ids = ["new0", "new1", *kept]
    query_lengths = np.array(
        [448 if rid in {"new0", "new1"} else 160 if rid in prefill_ids else 4 if rid == "r21" else 6
         for rid in next_ids],
        np.int32,
    )
    ends = np.cumsum(query_lengths)
    total = int(ends[-1])
    requests = {
        rid: SimpleNamespace(spec_token_ids=[], is_prefill_chunk=rid in prefill_ids, is_finished=lambda: False)
        for rid in request_ids
    }
    scheduler = object.__new__(Scheduler)
    scheduler.requests = requests
    scheduler.structured_output_manager = SimpleNamespace(validate_tokens=lambda request, tokens: tokens)
    scheduler.vllm_config = SimpleNamespace(
        speculative_config=SimpleNamespace(method="dflash"),
        additional_config={"dflash_device_draft_ids": True, "dflash_inline_draft_slots": True},
    )
    runner = object.__new__(NPUModelRunner310)
    runner.device, runner.pin_memory = device, True
    runner.vllm_config = SimpleNamespace(additional_config=scheduler.vllm_config.additional_config,
                                         kv_transfer_config=None)
    runner.num_spec_tokens, runner.max_num_reqs = k, batch
    runner.use_async_scheduling = runner.enable_prompt_embeds = False
    runner.dcp_size = 1
    runner.with_prefill, runner._uniform_dflash_sample = True, False
    runner._dflash_target_graph = None
    runner._keep_dflash_drafts_on_device = True
    runner._dflash_trace_limit = runner._dflash_trace_step = 0
    runner._dflash_draft_scatter = None
    runner.draft_token_ids_event = torch.npu.Event()
    runner.draft_token_ids_copy_stream = torch.npu.Stream()
    runner.draft_token_ids_cpu = torch.empty((batch, k), dtype=torch.int64, pin_memory=True)
    runner._draft_token_ids = torch.empty((batch, k), dtype=torch.int64, device=device)
    runner._drafts_pending_readback = None
    runner._resident_dflash_drafts = {}
    runner._consumed_dflash_drafts = {}

    def validate(ids):
        if any(row and row[0] == -2 for row in ids):
            raise RuntimeError("invalid draft metadata")

    runner.drafter = SimpleNamespace(
        device_handoff_enabled=True, use_dflash2_selector=True, validate_draft_token_ids=validate,
    )
    capacity = (total + 7) // 8 * 8 + 8
    runner.input_ids = CpuGpuBuffer(capacity, dtype=torch.int32, device=device, pin_memory=True)
    runner.input_ids.gpu[total:].fill_(-739)
    verified = torch.empty_like(runner.input_ids.gpu)
    if args.capture_patch:
        fixed_candidates = torch.zeros((batch, k), dtype=torch.int64, device=device)
        fixed_tiles = CpuGpuBuffer(batch * k, 16, dtype=torch.int32, device=device, pin_memory=True)
        fixed_tiles.gpu.fill_(-1)
        torch.npu.synchronize()
        patch_graph = torch.npu.NPUGraph()
        with torch.npu.graph(patch_graph):
            torch.ops.dflash_310p.patch_draft_ids_(fixed_candidates, fixed_tiles.gpu, runner.input_ids.gpu, 7)

        def replay_patch(tokens, sources, destinations, end):
            del end
            dest = np.asarray(destinations, dtype=np.int32)
            tiles, rows = np.unique(dest // 8, return_inverse=True)
            fixed_tiles.np[:, :9] = -1
            fixed_tiles.np[: len(tiles), 0] = tiles * 8
            fixed_tiles.np[rows, 1 + dest % 8] = sources
            fixed_candidates.copy_(tokens)
            fixed_tiles.copy_to_gpu()
            patch_graph.replay()

        runner._patch_mixed_draft_ids = replay_patch
    producer_data = torch.arange(batch * k, dtype=torch.int64).view(batch, k) + 19
    source = producer_data.to(device)
    hidden = torch.ones((384, 1024), dtype=torch.float16, device=device)
    weight = torch.full((1024, 1024), 2**-10, dtype=hidden.dtype, device=device)
    projection = torch.empty_like(hidden)
    torch.mm(hidden, weight, out=projection)
    torch.npu.synchronize()
    draft, verify = torch.npu.NPUGraph(), torch.npu.NPUGraph()
    with torch.npu.graph(draft):
        for _ in range(args.projections):
            torch.mm(hidden, weight, out=projection)
        runner._draft_token_ids.copy_(source)
    with torch.npu.graph(verify):
        verified.copy_(runner.input_ids.gpu)
    seed_input = np.arange(total, dtype=np.int32) + 3000
    starts = np.concatenate(([0], ends[:-1]))
    expected = seed_input.copy()
    for row, rid in enumerate(next_ids):
        if rid in requests and rid not in prefill_ids:
            width = int(query_lengths[row]) - 1
            expected[ends[row] - width : ends[row]] = producer_data[request_ids.index(rid), :width].numpy()

    def roundtrip(mixed_device, step, *, check=False):
        scheduler._dflash_inline_slots_delivered = False
        for request in requests.values():
            request.spec_token_ids = []
        runner._resident_dflash_drafts.clear()
        runner.input_batch = SimpleNamespace(
            num_reqs=batch,
            req_ids=request_ids,
            sampling_metadata=SimpleNamespace(all_greedy=True),
        )
        runner._dflash_mixed_device_draft_ids = mixed_device
        phases = {}
        name = f"DFV/probe/{'resident' if mixed_device else 'host'}/{step}"

        def span(phase):
            return stage(args.mstx, f"{name}/{phase}", phases)

        with span("draft_submit"):
            draft.replay()
        if args.mstx:
            torch_npu.npu.mstx.mark(f"{name}/draft_done_device", stream=torch.npu.current_stream())
        with span("candidate_copy"):
            runner._copy_draft_token_ids_to_cpu(SimpleNamespace(has_structured_output_requests=False))
        if check:
            assert (runner._drafts_pending_readback is not None) == mixed_device, "incorrect dispatch"
        with span("inline_publish"):
            slots = runner._device_draft_slots_for_output(request_ids)
            _publish_inline_dflash_slots(scheduler, SimpleNamespace(req_ids=request_ids, spec_token_ids=slots))
        if not scheduler._dflash_inline_slots_delivered:
            with span("take_and_wait"):
                reply = runner.take_draft_token_ids()
            with span("commit_candidates"):
                scheduler.update_draft_token_ids(reply)

        # Only the host request-to-row edits are simulated here. Scheduler's
        # actual update above still owns filtering and storing draft entries.
        with span("select_rows"):
            packed = seed_input.copy()
            scheduled = {}
            for rid, end, start in zip(next_ids, ends, starts, strict=True):
                if rid not in requests:
                    continue
                ids = requests[rid].spec_token_ids[:end - start - 1]
                if ids:
                    scheduled[rid] = ids
                    packed[end - len(ids) : end] = ids
            runner.input_ids.np[:total] = packed
            runner.input_batch = SimpleNamespace(
                prev_sampled_token_ids=None,
                req_id_to_index={rid: row for row, rid in enumerate(next_ids)},
                spec_token_ids=[list(scheduled.get(rid, ())) for rid in next_ids],
                num_tokens_no_spec=[0] * batch,
                token_ids_cpu=np.zeros((batch, k), dtype=np.int32),
            )
        with span("target_stage"):
            runner._prepare_input_ids(SimpleNamespace(scheduled_spec_decode_tokens=scheduled), batch, total, ends)
        if args.mstx:
            torch_npu.npu.mstx.mark(f"{name}/verify_ready_device", stream=torch.npu.current_stream())
        with span("verify_submit"):
            verify.replay()
        with span("restore_cpu_mirror"):
            runner._read_back_consumed_dflash_drafts()
        with span("drain_probe"):
            torch.npu.synchronize()
        if check:
            observed = verified.cpu().numpy()
            np.testing.assert_array_equal(observed[:total], expected)
            np.testing.assert_array_equal(observed[total:], -739)
            for rid, start, end in zip(next_ids, starts, ends, strict=True):
                row = runner.input_batch.req_id_to_index[rid]
                if rid in scheduled:
                    np.testing.assert_array_equal(
                        runner.input_batch.spec_token_ids[row], expected[end - len(scheduled[rid]) : end]
                    )
        return phases

    for resident in (False, True):
        roundtrip(resident, "check", check=True)
    samples = {False: [], True: []}
    through_verify = ("draft_submit", "candidate_copy", "inline_publish", "take_and_wait",
                      "commit_candidates", "select_rows", "target_stage", "verify_submit")
    for i in range(args.repeats):
        for option in (bool(i % 2), not bool(i % 2)):
            phase = roundtrip(option, i)
            phase["through_verify_submit"] = sum(phase.get(key, 0) for key in through_verify)
            phase["total_including_probe_drain"] = phase["through_verify_submit"] + phase["restore_cpu_mirror"] + phase["drain_probe"]
            samples[option].append(phase)
    return {
        "status": "PASSED",
        "scope": "single rank; real worker/scheduler handoff methods; synthetic forwards and row allocation",
        "versions": {name: version(name) for name in ("torch", "torch-npu", "vllm", "vllm-ascend")},
        "device": torch.npu.get_device_name(device),
        "rows": batch, "k": k, "next_query_tokens": total, "draft_projections": args.projections,
        "dynamic_kernel_graph_bitwise": args.library is not None,
        "patch_launch": "fixed_address_graph" if args.capture_patch else "eager",
        "host_p50_us": {
            label: {key: statistics.median(row[key] for row in samples[option]) for key in samples[option][0]}
            for option, label in ((False, "host"), (True, "resident"))
        },
        "samples_us": {"host": samples[False], "resident": samples[True]},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=40)
    parser.add_argument("--projections", type=int, default=48)
    parser.add_argument("--mstx", action="store_true")
    parser.add_argument("--capture-patch", action="store_true", help="Ablate fixed-address replay of the patch kernel")
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.repeats < 1 or args.projections < 0:
        parser.error("repeats must be positive and projections must be nonnegative")
    with torch.inference_mode():
        result = run(args)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["host_p50_us"], indent=2), flush=True)


if __name__ == "__main__":
    main()
