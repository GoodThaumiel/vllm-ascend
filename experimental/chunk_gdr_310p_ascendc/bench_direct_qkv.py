# SPDX-License-Identifier: Apache-2.0
"""Compare Conv1d column packing with direct contiguous Q/K/V writeback."""

import argparse
import json
import statistics
from itertools import accumulate
from pathlib import Path

import torch
import torch_npu

CHANNELS = 4096
PITCH = 6144
CASES = (
    ((1, 2, 63, 65), 1),
    ((2064, 2064, 2064, 2000), 0),
    ((2016, 1952, 1912, 1928), 12),
    ((2064, 2000, 2048, 2048), 1),
    ((1496, 1537, 1525, 1554), 1),
)


def span_rows(lengths, spec_requests_between):
    # A K7 verify request contributes eight rows to the fused projection.
    span_start = 0
    rows = []
    for length in lengths:
        rows.extend(range(span_start, span_start + length))
        span_start += length + 8 * spec_requests_between
    return rows, span_start


def check_case(device, lengths, spec_requests_between, warmup, repeats):
    rows, total_rows = span_rows(lengths, spec_requests_between)
    torch.manual_seed(310)
    projection = torch.randn(total_rows + 2, PITCH, device=device, dtype=torch.float16) * 0.25
    # A nonzero aligned offset and the untouched Z columns model the real view.
    x = projection[1:-1, 16 : CHANNELS + 16]
    weight = torch.randn(4, CHANNELS, device=device, dtype=torch.float16) * 0.125
    seed = torch.randn(len(lengths) + 2, 10, CHANNELS, device=device, dtype=torch.float16) * 0.125
    state = seed.clone()
    indices = torch.tensor([0, *rows, total_rows - 1], device=device, dtype=torch.int64)[1:-1]
    offsets = torch.tensor([0, *accumulate(lengths)], device=device, dtype=torch.int32)
    slots = torch.arange(1, len(lengths) + 1, device=device, dtype=torch.int32).flip(0).contiguous()
    warm = slots.remainder(2)
    ops = torch.ops.prefill_310p_conv

    source_rows = indices if spec_requests_between else None
    conv_args = x, weight, state, offsets, slots, warm

    def pack():
        qkv = ops.conv_indexed(*conv_args, source_rows) if source_rows is not None else ops.conv_strided(*conv_args)
        return torch.cat([part.reshape(-1) for part in qkv.split((1024, 1024, 2048), -1)])

    def direct():
        return ops.conv_split_qkv(*conv_args, source_rows)

    calls = {"pack": pack, "direct": direct}
    expected = pack()
    expected_state = state.clone()
    state.copy_(seed)
    output = direct()
    for actual, ref in zip(output.split(4 * CHANNELS), expected.split(4 * CHANNELS), strict=True):
        torch.testing.assert_close(actual.cpu().view(torch.int16), ref.cpu().view(torch.int16), atol=0, rtol=0)
    torch.testing.assert_close(state.cpu().view(torch.int16), expected_state.cpu().view(torch.int16), atol=0, rtol=0)
    torch.testing.assert_close(state[[0, -1]].cpu(), seed[[0, -1]].cpu(), atol=0, rtol=0)

    samples = {mode: [] for mode in calls}
    start, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
    for mode in ("pack", "direct", "direct", "pack"):
        for _ in range(warmup):
            state.copy_(seed)
            calls[mode]()
        torch.npu.synchronize()
        times = []
        for _ in range(repeats):
            state.copy_(seed)
            start.record()
            calls[mode]()
            end.record()
            end.synchronize()
            times.append(start.elapsed_time(end))
        samples[mode].append({"p50_ms": statistics.median(times), "samples_ms": times})

    return {
        "status": "PASSED",
        "lengths": lengths,
        "verify_requests": len(lengths) * spec_requests_between,
        "tokens": total_rows,
        "input_stride": list(x.stride()),
        "samples": samples,
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=25)
    args = parser.parse_args()
    if args.warmup < 0 or args.repeats < 1:
        parser.error("Expected nonnegative warmup and at least one repeat")
    device = torch.device(f"npu:{args.device}")
    torch.npu.set_device(device)
    torch.npu.set_compile_mode(jit_compile=False)
    torch.set_num_threads(1)
    torch.ops.load_library(str(args.library.resolve(strict=True)))
    assert hasattr(torch.ops.prefill_310p_conv, "conv_split_qkv")
    with args.output.open("w", buffering=1) as output:
        print(
            json.dumps(
                {
                    "device": torch.npu.get_device_name(device),
                    "torch": torch.__version__,
                    "torch_npu": torch_npu.__version__,
                    "warmup": args.warmup,
                    "repeats": args.repeats,
                }
            ),
            file=output,
        )
        for lengths, requests in CASES:
            report = json.dumps(check_case(device, lengths, requests, args.warmup, args.repeats))
            print(report, file=output)
            print(report, flush=True)


if __name__ == "__main__":
    main()
