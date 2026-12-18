# SPDX-License-Identifier: Apache-2.0
"""Four-layer FULL_DECODE_ONLY replay checks. No HTTP or real checkpoint required."""

import os

import torch
from profile_window import sample
from vllm.config import CUDAGraphMode
from vllm.forward_context import BatchDescriptor, get_forward_context

from vllm_ascend._310p.ops.qwen4_state import DecodeInputs, Row, Step
from vllm_ascend.compilation.acl_graph import ACLGraphWrapper
from vllm_ascend.ops.rotary_embedding import update_cos_sin


def profile_step(captured_graphs, cfg, model, step, ids, pos, at, reset, forward, control, decode, mixed):
    ctx = get_forward_context()
    ctx.skip_compiled = True
    n = ids.numel()
    pages = at.block_tables.size(1)
    layers = model.language_model.model.layers
    ix = layers[3].self_attn.indexer
    buffers = DecodeInputs(64, 4200, ids.device)

    def prepare():
        buffers.prepare(ctx.qwen4_step, n, model, ids)
        ctx.qwen4_decode = buffers

    def snapshot():
        return [t[:64].clone() for t in (ix.keys, ix.tail, layers[1].ple.history)] + [
            t[1 : n + 1].clone() for layer in layers[:3] for t in layer.linear_attn.kv_cache
        ]

    reference = None
    for label, fn in (("q4", forward), ("q36", control)):
        ctx.qwen4_decode = None
        ctx.cudagraph_runtime_mode = CUDAGraphMode.NONE
        ctx.capturing = False
        reset()
        ref = fn().cpu()
        assert torch.isfinite(ref).all() and ref.abs().max() > 0
        if not decode:
            reset()
            y = sample(label + ("_mixed" if mixed else "_prefill"), fn)
            torch.testing.assert_close(y.cpu(), ref, atol=0.002, rtol=0.01)
            print("EAGER", label, n, flush=True)
            if label == "q4" and os.getenv("Q4_PAIRED"):
                from paired_boundary import check_and_time

                check_and_time(captured_graphs, cfg, model, step, reset, forward, None, prepare, control, n)
            continue

        expected = snapshot()
        reset()
        if label == "q4":
            prepare()
        fn()
        torch.npu.synchronize()
        ctx.batch_descriptor = BatchDescriptor(num_tokens=n, num_reqs=n, uniform=True)
        ctx.cudagraph_runtime_mode = CUDAGraphMode.FULL
        wrapper = ACLGraphWrapper(fn, cfg, CUDAGraphMode.FULL)
        if label == "q4":
            ctx.qwen4_step = Step.profile(n, 0)
            prepare()
        captured_graphs.append(wrapper)
        captured = wrapper()
        ctx.capturing = False
        assert wrapper.concrete_aclgraph_entries[ctx.batch_descriptor].aclgraph is not None
        ctx.qwen4_step = step
        reset()
        if label == "q4":
            prepare()
        y = sample(f"{label}_decode{n}", wrapper)
        actual = y.cpu()
        print("REPLAY", label, n, float((actual - ref).abs().max()), flush=True)
        torch.testing.assert_close(actual, ref, atol=0.002, rtol=0.01)
        if label == "q4":
            for a, b in zip(snapshot(), expected):
                torch.testing.assert_close(a.cpu(), b.cpu(), atol=0, rtol=0)
            # Same capture, new input addresses forbidden. Swap request slots
            # and physical page rows and cross the sparse/partial boundaries.
            histories = ([2050, 2051, 3799, 3800, 5, 2047, 2048, 2049] * 8)[:n]
            if n == 1:
                histories = [2051]
            rows = tuple(Row(i, i + 1, h, n - 1 - i) for i, h in enumerate(histories))
            tokens = (step.ids + 101) % 4096
            ctx.qwen4_step = Step(rows, tokens, step.offsets, step.history + 17)
            ids.copy_(tokens)
            pos.copy_(torch.tensor(histories))
            update_cos_sin(pos)
            at.block_tables.copy_(torch.arange(n * pages, dtype=torch.int32).reshape(n, pages).flip(0))
            at.slot_mapping.copy_(
                torch.tensor([(n - 1 - i) * 4224 + h for i, h in enumerate(histories)], dtype=torch.int32)
            )
            at.seq_lens.copy_(torch.tensor(histories, dtype=torch.int32) + 1)
            ctx.qwen4_decode = None
            ctx.cudagraph_runtime_mode = CUDAGraphMode.NONE
            # Exercise nonzero per-request histories, including slots which
            # are in a different order after rescheduling.
            cache = [ix.keys[:n], ix.tail[:n], layers[1].ple.history[:n]]
            seeded = [torch.randn_like(t) * 0.02 for t in cache]

            def restore(cache=cache, seeded=seeded):
                reset()
                for dst, src in zip(cache, seeded):
                    dst.copy_(src)

            restore()
            other = fn().cpu()
            assert not torch.equal(other, ref)
            state = snapshot()
            restore()
            prepare()
            ctx.cudagraph_runtime_mode = CUDAGraphMode.FULL
            again = wrapper().cpu()
            print("DYNAMIC", n, float((again - other).abs().max()), flush=True)
            torch.testing.assert_close(again, other, atol=0.002, rtol=0.01)
            for a, b in zip(snapshot(), state):
                torch.testing.assert_close(a.cpu(), b.cpu(), atol=0, rtol=0)
            if n > 1:
                restore()
                ctx.qwen4_step = Step(rows[:-1], tokens[:-1], step.offsets[:-1], step.history[:-1] + 17)
                prepare()
                partial = wrapper().cpu()
                torch.testing.assert_close(partial[:-1], again[:-1], atol=0.002, rtol=0.01)
                # The unscheduled slot is the final row in the reversed order.
                for dst, src in zip(cache, seeded):
                    torch.testing.assert_close(dst[0].cpu(), src[0].cpu(), atol=0, rtol=0)
                print("PADDED", n - 1, n, flush=True)
            ids.copy_(step.ids)
            pos.fill_(3799)
            update_cos_sin(pos)
            at.block_tables.copy_(torch.arange(n * pages, dtype=torch.int32).reshape(n, pages))
            at.slot_mapping.copy_(torch.arange(n, dtype=torch.int32) * 4224 + 3799)
            at.seq_lens.fill_(3800)
            ctx.qwen4_step = step
        if label == "q4":
            reference = wrapper
        elif os.getenv("Q4_PAIRED"):
            from paired_boundary import check_and_time

            ctx.qwen4_step = step
            prepare()
            check_and_time(captured_graphs, cfg, model, step, reset, forward, reference, prepare, wrapper, n)
        del captured
