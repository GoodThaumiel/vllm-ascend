# SPDX-License-Identifier: Apache-2.0
"""Check tiled 310P prefill Conv1d and checkpoint updates against native operations."""

import argparse
import json

import torch
import torch_npu  # noqa: F401

from vllm_ascend._310p.ops.gdn_prefill import (
    load_prefill_conv_library,
    prefill_conv,
    store_prefill_checkpoint,
)


def check_conv(device):
    from vllm_ascend.utils import enable_custom_op

    if not enable_custom_op():
        raise RuntimeError("The installed native 310P Conv1d operator is required")
    if load_prefill_conv_library() is None:
        raise RuntimeError("Install the 310P3 operator bundle with scripts/build_310p_dflash_ops.sh")
    channels, history = 4096, 10
    for lengths in ((1, 2, 3, 33), (111, 497, 1040, 2353), (1999, 2002), (2048, 2048)):
        batch = len(lengths)
        print(f"Conv1d lengths={lengths}: prepare inputs", flush=True)
        x = (torch.randn(sum(lengths), channels) * 0.20).half().to(device)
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
        actual = prefill_conv(x, weight, candidate[1:], offsets, slots, warm)
        if actual is None:
            raise AssertionError("tiled Conv1d did not dispatch")
        torch.testing.assert_close(candidate[1:].cpu(), native_state.cpu(), atol=0, rtol=0)
        torch.testing.assert_close(candidate[0].cpu(), base[0].cpu(), atol=0, rtol=0)
        for begin in range(0, x.shape[0], 128):
            end = begin + 128
            torch.testing.assert_close(actual[begin:end].cpu(), expected[begin:end].cpu(), atol=0, rtol=0)
        print(json.dumps({"stage": "conv", "lengths": lengths, "status": "PASSED"}), flush=True)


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
    args = parser.parse_args()
    torch.manual_seed(310)
    torch.set_num_threads(1)
    device = torch.device(f"npu:{args.device}")
    torch.npu.set_device(device)
    torch.npu.set_compile_mode(jit_compile=False)
    if args.stage == "conv":
        check_conv(device)
    else:
        check_checkpoint(device)


if __name__ == "__main__":
    main()
