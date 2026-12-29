# SPDX-License-Identifier: Apache-2.0
"""Offer a reusable recurrent checkpoint at the last captured block-aligned bin."""


def boundary(request, block, upper, clipped, local, external, initial, pending):
    # Don't change the alignment of fork points, resumed outputs, transfers,
    # decode, over-budget chunks or interrupted continuations.
    if (
        block != 896
        or external
        or local
        or request.resumable
        or request.num_output_placeholders
        or request.num_output_placeholder_steps
        or request.num_prompt_tokens != request.num_tokens
        or request.num_computed_tokens + upper != request.num_prompt_tokens
        or request.shared_prefix_boundary > request.num_computed_tokens
        or not 3 * block < request.num_prompt_tokens < 4 * block
        or clipped >= upper
    ):
        return 0
    if initial and not request.num_computed_tokens and clipped == 3 * block:
        return 1
    if (
        pending == request.request_id
        and request.num_computed_tokens == 2 * block
        and clipped == block
        and request.is_prefill_chunk
    ):
        return 2
    return 0
