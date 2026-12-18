# SPDX-License-Identifier: Apache-2.0
"""Same-process four-layer A/B. Export 581266b:qwen4_hc.py as q4ref581.py."""

import os
import statistics
import time
from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import torch
from vllm.config import CUDAGraphMode
from vllm.forward_context import get_forward_context

from vllm_ascend._310p.ops import qwen4_hc, qwen4_index, qwen4_ple, qwen4_qsa
from vllm_ascend.compilation.acl_graph import ACLGraphWrapper


@contextmanager
def original():
    with ExitStack() as stack:
        stack.enter_context(patch.object(qwen4_qsa, "_direct_decode", return_value=False))
        stack.enter_context(patch.object(qwen4_hc, "_signed_gate", lambda: False))
        if os.getenv("Q4_PAIRED") == "3be80a6":
            yield
            return
        import q4ref581

        for name in ("_mix", "mix", "combine"):
            stack.enter_context(patch.object(qwen4_hc.GatedResidual310, name, getattr(q4ref581.GatedResidual310, name)))
        stack.enter_context(patch.object(qwen4_ple, "_use_ple_gate", lambda q: False))
        stack.enter_context(patch.object(qwen4_ple, "grouped_norm", lambda layer, x: layer(x)))
        stack.enter_context(patch.object(qwen4_qsa, "sparse_nz", lambda *a: None))
        stack.enter_context(
            patch.object(qwen4_index, "graph_scores", lambda q, k, s: qwen4_index._score(q, k.index_select(0, s)))
        )
        yield


def check_and_time(graphs, cfg, model, step, reset, forward, wrapper, prepare, control, n):
    ctx = get_forward_context()
    mode = ctx.cudagraph_runtime_mode
    oldstep = ctx.qwen4_step
    if wrapper is not None:
        from vllm_ascend._310p.ops.qwen4_state import Step

        with original():
            base = ACLGraphWrapper(forward, cfg, CUDAGraphMode.FULL)
            graphs.append(base)
            ctx.qwen4_step = Step.profile(n, 0)
            prepare()
            base()
            ctx.capturing = False
            ctx.qwen4_step = oldstep
            prepare()
    else:
        base = wrapper = forward
    results = []

    def call(f):
        reset()
        torch.npu.synchronize()
        start = time.perf_counter_ns()
        y = f()
        torch.npu.synchronize()
        return (time.perf_counter_ns() - start) * 1e-6, y

    for i in range(8):
        times = [0] * 3
        for j in [0, 1, 2] if i % 2 else [2, 1, 0]:
            if j == 1:
                with original():
                    times[j], out = call(base)
            else:
                times[j], out = call((control, base, wrapper)[j])
            if i == 0 and j != 0:
                last = (step.offsets[1:] - 1).to(out.device)
                logits = model.compute_logits(out.index_select(0, last)).cpu().float()
                if j == 2:
                    observed = out.cpu()
                    observed_logits = logits
                else:
                    for name, a, b in (("hidden", observed, out.cpu()), ("logits", observed_logits, logits)):
                        diff = a.float() - b.float()
                        print(
                            "ACCURACY",
                            n,
                            name,
                            float(diff.abs().max()),
                            float(diff.norm() / b.float().norm()),
                            int((diff.abs() > 0.002 + 0.01 * b.float().abs()).sum()),
                            flush=True,
                        )
                        torch.testing.assert_close(a, b, atol=0.002, rtol=0.01)
        if i:
            results.append(times)
    print("PAIRED", n, [round(statistics.median(x), 4) for x in zip(*results)], results, flush=True)
    ctx.cudagraph_runtime_mode = mode
