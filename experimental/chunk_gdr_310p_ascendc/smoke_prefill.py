# SPDX-License-Identifier: Apache-2.0
"""Check tiled 310P prefill Conv1d and checkpoint updates against native operations."""

import argparse
import json
import math
import statistics
from pathlib import Path

import torch
import torch_npu  # noqa: F401

from vllm_ascend._310p.ops.gdn_prefill import (
    load_prefill_conv_library,
    prefill_conv,
    store_prefill_checkpoint,
)


def measure_conv(conv, args, seed_state, warmup, iterations, *, pack):
    x, weight, state, offsets, slots, warm = args

    def run():
        conv(x.contiguous() if pack else x, weight, state, offsets, slots, warm)

    for _ in range(warmup):
        state.copy_(seed_state)
        run()
    torch.npu.synchronize()
    start, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
    samples = []
    for _ in range(iterations):
        state.copy_(seed_state)
        start.record()
        run()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end))
    return {
        "p50_ms": statistics.median(samples),
        "p90_ms": sorted(samples)[math.ceil(iterations * 0.9) - 1],
    }


def check_conv(device, layouts, library, iterations, strided_input):
    from vllm_ascend.utils import enable_custom_op

    if not enable_custom_op():
        raise RuntimeError("The installed native 310P Conv1d operator is required")
    if library is not None:
        torch.ops.load_library(str(library.resolve(strict=True)))
    elif load_prefill_conv_library() is None:
        raise RuntimeError("Install the 310P3 operator bundle with scripts/build_310p_dflash_ops.sh")
    ops = torch.ops.prefill_310p_conv
    if strided_input and not hasattr(ops, "conv_strided"):
        raise RuntimeError("The Conv1d library does not register conv_strided")
    channels, history = 4096, 10
    for lengths in layouts:
        batch = len(lengths)
        print(f"Conv1d lengths={lengths}: prepare inputs", flush=True)
        x_cpu = (torch.randn(sum(lengths), channels) * 0.20).half()
        x = x_cpu.to(device)
        x_view = x
        if strided_input:
            # Match the projected [Q,K,V,Z] row pitch and include a nonzero,
            # aligned storage offset with poisoned neighboring rows and columns.
            backing_cpu = torch.full((x.shape[0] + 2, 6144), -17.0, dtype=torch.float16)
            backing_cpu[1:-1, 16 : channels + 16].copy_(x_cpu)
            backing = backing_cpu.to(device)
            x_view = backing[1:-1, 16 : channels + 16]
        weight = (torch.randn(channels, 4) * 0.21).half().to(device).t()
        base = (torch.randn(batch + 3, history, channels) * 0.20).half().to(device)
        candidate = base.clone()
        native_state = base[1:].clone()
        offsets = torch.tensor([0, *lengths], dtype=torch.int32).cumsum(0, dtype=torch.int32).to(device)
        slots = torch.arange(batch, 0, -1, dtype=torch.int32).to(device)
        warm = torch.tensor([i % 2 == 1 for i in range(batch)], dtype=torch.bool).to(device)
        expected = torch.ops._C_ascend.npu_causal_conv1d_310(
            x,
            weight.contiguous(),
            bias=None,
            conv_states=native_state,
            query_start_loc=offsets,
            cache_indices=slots,
            initial_state_mode=warm,
            num_accepted_tokens=None,
            activation_mode=1,
            pad_slot_id=-1,
            run_mode=0,
        )
        actual = prefill_conv(x_view, weight, candidate[1:], offsets, slots, warm)
        if actual is None:
            raise AssertionError("tiled Conv1d did not dispatch")
        torch.testing.assert_close(candidate[1:].cpu(), native_state.cpu(), atol=0, rtol=0)
        torch.testing.assert_close(candidate[0].cpu(), base[0].cpu(), atol=0, rtol=0)
        for begin in range(0, x.shape[0], 128):
            end = begin + 128
            torch.testing.assert_close(actual[begin:end].cpu(), expected[begin:end].cpu(), atol=0, rtol=0)
        if strided_input:
            for value, ref in zip(backing.split(128), backing_cpu.split(128), strict=True):
                torch.testing.assert_close(value.cpu(), ref, atol=0, rtol=0)
        report = {"stage": "conv", "lengths": lengths, "input_stride": x_view.stride(0), "status": "PASSED"}
        if iterations:
            warmup = 5
            args = (x_view, weight.contiguous(), candidate[1:], offsets, slots, warm.int())
            native_layout = measure_conv(ops.conv_tile32, args, base[1:], warmup, iterations, pack=True)
            report.update(
                conv_device_p50_ms=native_layout["p50_ms"],
                conv_device_p90_ms=native_layout["p90_ms"],
                warmup=warmup,
                iterations=iterations,
            )
            if strided_input:
                report["strided_timings"] = [
                    {
                        "copy_then_conv": native_layout,
                        "direct": measure_conv(ops.conv_strided, args, base[1:], warmup, iterations, pack=False),
                    },
                    {
                        "direct": measure_conv(ops.conv_strided, args, base[1:], warmup, iterations, pack=False),
                        "copy_then_conv": measure_conv(ops.conv_tile32, args, base[1:], warmup, iterations, pack=True),
                    },
                ]
        print(json.dumps(report), flush=True)


def check_checkpoint(device):
    for strided in (False, True):
        for batch in (1, 4, 16):
            shape = (2 * (batch + 3), 16, 128, 128)
            print(f"Checkpoint batch={batch} strided={strided}: prepare inputs", flush=True)
            expected = torch.full(shape, -0.5, dtype=torch.float16)
            backing = expected.to(device)
            pool = backing[1::2] if strided else backing[1:]
            source = torch.randn(batch, *shape[1:], dtype=torch.float16)
            slots = torch.arange(batch, 0, -1, dtype=torch.int32)
            expected_pool = expected[1::2] if strided else expected[1:]
            expected_pool[slots] = source
            print("Checkpoint write on device", flush=True)
            store_prefill_checkpoint(pool, slots.to(device), source.to(device), allow_index_copy=True)
            for actual, ref in zip(backing.split(4), expected.split(4), strict=True):
                torch.testing.assert_close(actual.cpu(), ref, atol=0, rtol=0)
            print(json.dumps({"stage": "checkpoint", "stride": pool.stride(0), "batch": batch, "status": "PASSED"}))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--stage", choices=("conv", "checkpoint"), required=True)
    parser.add_argument("--library", type=Path, help="Use an isolated prefill Conv1d library")
    parser.add_argument("--conv-lengths", action="append", type=int, nargs="+", help="Packed sequence lengths")
    parser.add_argument("--iterations", type=int, default=0, help="Timed Conv1d samples per shape")
    parser.add_argument(
        "--strided-input", action="store_true", help="Read a 4096-column view of a 6144-column projection"
    )
    args = parser.parse_args()
    if args.stage != "conv" and (args.library or args.conv_lengths or args.iterations or args.strided_input):
        parser.error("Convolution library, shapes and time samples require --stage conv")
    if args.iterations < 0 or any(
        len(lengths) > 128 or sum(lengths) > 16384 or any(length <= 0 for length in lengths)
        for lengths in args.conv_lengths or ()
    ):
        parser.error("Expected up to 128 positive sequence lengths with at most 16384 tokens")
    torch.manual_seed(310)
    torch.set_num_threads(1)
    device = torch.device(f"npu:{args.device}")
    torch.npu.set_device(device)
    torch.npu.set_compile_mode(jit_compile=False)
    if args.stage == "conv":
        layouts = args.conv_lengths or ((1, 2, 3, 33), (111, 497, 1040, 2353), (1999, 2002), (2048, 2048))
        check_conv(device, layouts, args.library, args.iterations, args.strided_input)
    else:
        check_checkpoint(device)


if __name__ == "__main__":
    main()
