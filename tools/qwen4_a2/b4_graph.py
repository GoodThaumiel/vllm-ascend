# SPDX-License-Identifier: Apache-2.0
"""Choose graphs by live geometry. Keep original decode and LoRA dispatch."""

from functools import wraps


def bucket(n, m, draft):
    if 896 < m <= 1616:
        return 1616 if n == 1 and m == 1616 and not draft else 1792
    if 1792 < m <= 2432:
        return 2432 if draft or (n >= 2 and m >= 1946) else 0
    return None


def attach(manager, draft=False):
    from vllm.v1.worker.gpu import cudagraph_utils as cg

    dispatch = manager.dispatch

    @wraps(dispatch)
    def pick(num_reqs, num_tokens, uniform_token_count, num_active_loras, max_query_len=None, num_ubatches=1):
        d = dispatch(num_reqs, num_tokens, uniform_token_count, num_active_loras, max_query_len, num_ubatches)
        if (
            d.cg_mode != cg.CUDAGraphMode.PIECEWISE
            or d.num_tokens not in (1616, 2432)
            or num_active_loras
            or num_ubatches != 1
        ):
            return d
        size = bucket(num_reqs, num_tokens, draft)
        if size is None or size == d.num_tokens:
            return d
        if not size:
            return cg.BatchExecutionDescriptor(
                cg_mode=cg.CUDAGraphMode.NONE,
                num_tokens=num_tokens,
                num_reqs=num_reqs,
                num_active_loras=manager._resolve_effective_loras(num_active_loras),
                num_ubatches=num_ubatches,
            )
        wide = dispatch(num_reqs, size, uniform_token_count, num_active_loras, max_query_len, num_ubatches)
        if wide.cg_mode != d.cg_mode or wide.num_tokens != size:
            raise RuntimeError("Missing B4 prefill graph")
        return wide

    manager.dispatch = pick
