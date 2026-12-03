# SPDX-License-Identifier: Apache-2.0
"""Isolate 310P GDN checkpoint reads and mixed-batch output writeback."""

import argparse
import json
from functools import partial
from pathlib import Path

import torch
import torch_npu

from vllm_ascend._310p.ops.gdn_prefill import index_copy_prefill_outputs, load_prefill_checkpoint

from .bench_gdn_packing import timed

HEADS = 16
DIM = 128


def assert_bits(actual, expected):
    torch.testing.assert_close(actual.cpu().view(torch.int16), expected.cpu().view(torch.int16), atol=0, rtol=0)


def bench_state(device, batch, strided, warmup, repeats):
    shape = (batch + 4, HEADS, DIM, DIM)
    torch.manual_seed(23)
    backing = torch.randn((2 * shape[0], *shape[1:]) if strided else shape, dtype=torch.float16)
    host_state = backing[1::2] if strided else backing
    host_slots = torch.arange(batch, 0, -1, dtype=torch.int32)
    warm = torch.arange(batch) % 2 == 0
    # Discarded slots can contain nonfinite values from an earlier request.
    host_state[host_slots[~warm].long()] = float("nan")
    expected = host_state[host_slots.long()]
    expected[~warm] = 0
    backing = backing.to(device)
    state = backing[1::2] if strided else backing
    slots = host_slots.to(device)
    mask = warm.to(device)
    slots64 = slots.long()

    def baseline():
        initial = state[slots].contiguous()
        initial[~mask, ...] = 0
        return initial

    def fill():
        return load_prefill_checkpoint(state, slots, mask, allow_masked_fill=True)

    def select():
        initial = state.index_select(0, slots64)
        return initial.masked_fill_(~mask[:, None, None, None], 0)

    result = {}
    for name, call in (("baseline", baseline), ("masked_fill", fill), ("select_fill", select)):
        actual = call()
        assert_bits(actual, expected)
        result[name] = timed(call, warmup, repeats)
    return {"stage": "state", "batch": batch, "strided": strided, "timings": result}


def bench_merge(device, rows, spec_rows, index_dtype, warmup, repeats, mode=None):
    torch.manual_seed(29)
    slots = torch.randperm(rows)
    parts = torch.cat((slots[spec_rows:].sort().values, slots[:spec_rows].sort().values)).to(device, dtype=index_dtype)
    prefill, spec = parts.split((rows - spec_rows, spec_rows))
    spec_ids = spec.to(torch.int64, copy=True)
    prefill_ids = prefill.to(torch.int64, copy=True)
    spec_out = torch.randn(spec_rows, HEADS, DIM, dtype=torch.float16, device=device)
    prefill_out = torch.randn(rows - spec_rows, HEADS, DIM, dtype=torch.float16, device=device)
    # Allow a tail on both sides of the output to detect a bad write or slice.
    backing = torch.empty(rows + 2, HEADS, DIM, dtype=torch.float16, device=device)
    out = backing[1:-1]

    def baseline():
        out[spec] = spec_out
        out[prefill] = prefill_out

    def one_index_put():
        out[torch.cat((spec, prefill))] = torch.cat((spec_out, prefill_out))

    def index_copy():
        out.index_copy_(0, spec_ids, spec_out)
        out.index_copy_(0, prefill_ids, prefill_out)

    def guarded_index_copy():
        if not index_copy_prefill_outputs(out, spec, prefill, spec_out, prefill_out):
            raise RuntimeError("ScatterUpdate did not dispatch for the tested layout")

    boundary = torch.full_like(backing[:1], -17).cpu()
    expected = torch.empty_like(out, device="cpu")
    expected[spec.cpu().long()] = spec_out.cpu()
    expected[prefill.cpu().long()] = prefill_out.cpu()
    result = {}
    for name, call in (
        ("baseline", baseline),
        ("one_index_put", one_index_put),
        ("prepacked_index_copy", index_copy),
        ("guarded_index_copy", guarded_index_copy),
    ):
        if mode is not None and name != mode:
            continue
        backing.fill_(-17)
        try:
            call()
            assert_bits(out, expected)
            assert_bits(backing[:1], boundary)
            assert_bits(backing[-1:], boundary)
        except (RuntimeError, AssertionError) as error:
            result[name] = {"status": "FAILED", "error": str(error)}
            continue
        result[name] = {"status": "PASSED", **timed(call, warmup, repeats)}
    return {"stage": "merge", "rows": rows, "spec_rows": spec_rows, "index_dtype": str(index_dtype), "timings": result}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument(
        "--profile-merge", choices=("baseline", "guarded_index_copy"), help="Run only 8192/256 INT64 mixed writeback"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.warmup < 0 or args.repeats < 1:
        parser.error("warmup must be nonnegative and repeats must be positive")
    device = torch.device(f"npu:{args.device}")
    torch.npu.set_device(device)
    torch.npu.set_compile_mode(jit_compile=False)
    if args.profile_merge:
        tasks = [partial(bench_merge, device, 8192, 256, torch.int64, args.warmup, args.repeats, args.profile_merge)]
    else:
        tasks = [
            partial(bench_state, device, batch, strided, args.warmup, args.repeats)
            for batch in (4, 16, 32, 64)
            for strided in (False, True)
        ]
        tasks += [
            partial(bench_merge, device, rows, spec, dtype, args.warmup, args.repeats)
            for rows, spec in ((4096, 96), (6144, 128), (8191, 128), (8192, 256))
            for dtype in (torch.int32, torch.int64)
        ]
    report = {"device": torch.npu.get_device_name(device), "torch_npu": torch_npu.__version__, "cases": []}
    for task in tasks:
        case = task()
        report["cases"].append(case)
        print(json.dumps(case), flush=True)
    required_modes = (args.profile_merge,) if args.profile_merge else ("baseline", "guarded_index_copy")
    required_passed = all(
        case["timings"][mode]["status"] == "PASSED"
        for case in report["cases"]
        if case["stage"] == "merge"
        for mode in required_modes
    )
    report["status"] = "PASSED" if required_passed else "FAILED"
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    if not required_passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
