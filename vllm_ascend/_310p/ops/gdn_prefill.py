# SPDX-License-Identifier: Apache-2.0
"""Optimized 310P GDN prefill convolution and checkpoint writeback."""

from pathlib import Path

import torch
import torch_npu
from vllm.logger import logger

from vllm_ascend._310p.operator_libraries import load_operator_library, operators_registered
from vllm_ascend._310p.ops.prefill_gmm import supports_device

CONV_WIDTH = 4
CONV_CHANNEL_TILE = 256
CONV_MAX_CHANNELS = 8192
CONV_MAX_TOKENS = 16384
CONV_MAX_REQUESTS = 128
FP16_ALIGNMENT_ELEMENTS = 16
BASE_NPU_FORMATS = (0, 2)  # NCHW and ND have no fractal packing.


def load_prefill_conv_library() -> Path | None:
    return load_operator_library("libprefill_310p_conv.so", "prefill_310p_conv", "conv_tile32")


def prefill_conv(x, weight, state, offsets, slots, has_state, *, source_rows=None, split_qkv=False):
    """Dispatch the tiled width-four SiLU convolution for packed prefill rows."""
    if (
        not operators_registered("prefill_310p_conv", "conv_tile32")
        or not supports_device(x.device)
        or x.ndim != 2
        or not 0 < x.shape[0] <= CONV_MAX_TOKENS
        or not 0 < x.shape[1] <= CONV_MAX_CHANNELS
        or x.shape[1] % CONV_CHANNEL_TILE
        or weight.shape != (CONV_WIDTH, x.shape[1])
        or state.ndim != 3
        or state.shape[1] < CONV_WIDTH - 1
        or state.shape[2] != x.shape[1]
        or not state.is_contiguous()
        or not all(t.dtype == torch.float16 and t.device == x.device for t in (x, weight, state))
        or any(t.storage_offset() % FP16_ALIGNMENT_ELEMENTS for t in (x, weight, state))
        or any(torch_npu.get_npu_format(t) not in BASE_NPU_FORMATS for t in (x, weight, state))
        or offsets is None
        or slots is None
        or has_state is None
        or slots.ndim != 1
        or not 0 < slots.numel() <= CONV_MAX_REQUESTS
        or offsets.shape != (slots.numel() + 1,)
        or has_state.shape != slots.shape
        or offsets.dtype != torch.int32
        or slots.dtype != torch.int32
        or has_state.dtype not in (torch.bool, torch.int32)
        or any(t.device != x.device for t in (offsets, slots, has_state))
    ):
        return None
    ops = torch.ops.prefill_310p_conv
    aligned_pitch = (
        x.stride(1) == 1
        and x.shape[1] <= x.stride(0) <= CONV_MAX_CHANNELS
        and x.stride(0) % FP16_ALIGNMENT_ELEMENTS == 0
    )
    tokens = x.shape[0]
    if source_rows is not None:
        if (
            not aligned_pitch
            or not 4096 <= source_rows.numel() <= tokens
            or source_rows.ndim != 1
            or source_rows.device != x.device
            or source_rows.dtype != torch.int64
            or not source_rows.is_contiguous()
            or not hasattr(ops, "conv_indexed")
        ):
            return None
        tokens = source_rows.numel()
    args = weight.contiguous(), state, offsets.contiguous(), slots.contiguous(), has_state.to(torch.int32).contiguous()
    if split_qkv and aligned_pitch and x.shape[1] == 4096 and 4096 <= tokens <= 8192 and hasattr(ops, "conv_split_qkv"):
        logger.info_once("310P prefill Conv1d direct Q/K/V output active", scope="process")
        packed = ops.conv_split_qkv(x, *args, source_rows)
        return tuple(t.view(1, tokens, -1, 128) for t in packed.split((tokens * 1024, tokens * 1024, tokens * 2048)))
    if source_rows is not None:
        logger.info_once("310P indexed prefill Conv1d active", scope="process")
        return ops.conv_indexed(x, *args, source_rows)
    logger.info_once("310P tiled prefill Conv1d active", scope="process")
    if aligned_pitch and not x.is_contiguous() and hasattr(ops, "conv_strided"):
        return ops.conv_strided(x, *args)
    return ops.conv_tile32(x.contiguous(), *args)


def store_prefill_checkpoint(state, slots, checkpoint, *, allow_index_copy):
    if (
        allow_index_copy
        and supports_device(state.device)
        and state.ndim == 4
        and state.dtype == torch.float16
        and slots.ndim == 1
        and slots.dtype in (torch.int32, torch.int64)
        and checkpoint.shape == (slots.numel(), *state.shape[1:])
    ):
        logger.info_once("310P prefill GDN checkpoint index_copy active", scope="process")
        state.index_copy_(0, slots.to(torch.int64), checkpoint)
    else:
        state[slots] = checkpoint


def load_prefill_checkpoint(state, slots, has_initial_state, *, allow_masked_fill=False):
    initial = state[slots].contiguous()
    if (
        allow_masked_fill
        and supports_device(initial.device)
        and initial.dtype == torch.float16
        and initial.shape[1:] == (16, 128, 128)
        and has_initial_state.shape == (initial.shape[0],)
        and has_initial_state.dtype == torch.bool
        and has_initial_state.device == initial.device
    ):
        return initial.masked_fill_(~has_initial_state[:, None, None, None], 0)
    initial[~has_initial_state, ...] = 0
    return initial


def index_copy_prefill_outputs(out, spec_indices, prefill_indices, spec_out, prefill_out) -> bool:
    """Use ScatterUpdate on the verified FP16 mixed-prefill output layout."""
    if not supports_device(out.device) or out.shape[1:] != (16, 128) or not 0 < out.shape[0] <= 8192:
        return False
    for output in (out, spec_out, prefill_out):
        if (
            output.device != out.device
            or output.dtype != torch.float16
            or output.shape[1:] != out.shape[1:]
            or output.storage_offset() % FP16_ALIGNMENT_ELEMENTS
            or not output.is_contiguous()
            or torch_npu.get_npu_format(output) not in BASE_NPU_FORMATS
        ):
            return False
    for indices, values in ((spec_indices, spec_out), (prefill_indices, prefill_out)):
        if (
            indices.device != out.device
            or indices.shape != (values.shape[0],)
            or indices.dtype not in (torch.int32, torch.int64)
            or not indices.is_contiguous()
        ):
            return False
    if spec_out.shape[0] + prefill_out.shape[0] != out.shape[0]:
        return False

    # MRv1's mixed metadata partitions the output rows into disjoint index sets.
    # The split index tensors may be views of a single argsort output.
    spec_rows = spec_indices.to(torch.int64, copy=spec_indices.storage_offset() != 0)
    prefill_rows = prefill_indices.to(torch.int64, copy=prefill_indices.storage_offset() != 0)
    out.index_copy_(0, spec_rows, spec_out)
    out.index_copy_(0, prefill_rows, prefill_out)
    return True
