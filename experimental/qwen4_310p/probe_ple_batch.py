# SPDX-License-Identifier: Apache-2.0
"""Verify slot ownership and every FP16 output against the released PLE convolution."""

from pathlib import Path

import torch
import torch_npu  # noqa: F401


def check():
    torch.npu.set_device(0)
    torch.npu.set_compile_mode(jit_compile=False)
    torch.manual_seed(42)
    torch.ops.load_library(str(Path(__file__).parent.resolve() / "build/libqwen4_310p_torch.so"))

    def rand(*shape):
        return torch.randn(shape, dtype=torch.float16, device="npu") * 0.3

    taps = rand(4, 8192)
    hist = rand(128, 9, 8192)
    ref = hist.clone()
    for lengths in (
        [1],
        [8],
        [9],
        [10],
        [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 16, 17, 18, 19],
        [1] * 63 + [3600],
        [3600],
        [2, 19, 1024, 1, 6],
    ):
        n = sum(lengths)
        x = rand(n, 8192)
        gated = rand(n, 8192)
        slots = torch.randperm(128)[: len(lengths)].tolist()
        for seq in range(3):
            parts = []
            idx = []
            offset = 0
            for i, (length, slot) in enumerate(zip(lengths, slots, strict=True)):
                past = bool(seq or i % 2)
                end = offset + length
                before = ref[slot] if past else torch.zeros_like(ref[slot])
                inp = torch.cat([before, x[offset:end]])
                parts.append(torch.ops.qwen4_310p.ple_conv(inp, taps))
                ref[slot].copy_(inp[-9:])
                idx.append([offset, end, slot, int(past), 0, 0, 0, 0])
                offset = end
            expected = gated + torch.cat(parts)
            actual = torch.ops.qwen4_310p.ple_batch(
                x, gated, taps, hist, torch.tensor(idx, dtype=torch.int32, device="npu")
            )
            torch.npu.synchronize()
            for label, a, b in (("output", actual, expected), ("history", hist, ref)):
                for i, (left, right) in enumerate(zip(a.split(64), b.split(64), strict=True)):
                    left, right = left.cpu(), right.cpu()
                    if not torch.equal(left, right):
                        print("DIFF", n, seq, label, i, (left - right).abs().max(), (left != right).sum(), flush=True)
                        torch.testing.assert_close(left, right, atol=0, rtol=0)
            slots.reverse()
        print("PASS", n, len(lengths), flush=True)


if __name__ == "__main__":
    with torch.inference_mode():
        check()
