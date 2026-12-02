# SPDX-License-Identifier: Apache-2.0
"""Opt-in 310P GDN prefill convolution and checkpoint writeback."""

from pathlib import Path

import torch
import torch_npu
from vllm.logger import logger

from vllm_ascend import envs
from vllm_ascend._310p.ops.prefill_gmm import supports_device

CONV_WIDTH = 4
CONV_CHANNEL_TILE = 256
CONV_MAX_CHANNELS = 8192
CONV_MAX_TOKENS = 16384
CONV_MAX_REQUESTS = 128
FP16_ALIGNMENT_ELEMENTS = 16
BASE_NPU_FORMATS = (0, 2)  # NCHW and ND have no fractal packing.


def load_prefill_conv_library() -> Path | None:
    setting = envs.VLLM_ASCEND_310P_PREFILL_CONV_LIBRARY
    if not setting:
        return None
    library = Path(setting).expanduser()
    if not library.is_absolute() or not library.is_file():
        raise ValueError("VLLM_ASCEND_310P_PREFILL_CONV_LIBRARY must be an absolute path to the built .so")
    library = library.resolve()
    torch.ops.load_library(str(library))
    if not hasattr(torch.ops.prefill_310p_conv, "conv_tile32"):
        raise RuntimeError(f"310P prefill Conv library did not register prefill_310p_conv.conv_tile32: {library}")
    return library


def prefill_conv(x, weight, state, offsets, slots, has_state):
    """Dispatch the tiled width-four SiLU convolution for packed prefill rows."""
    if (
        not envs.VLLM_ASCEND_310P_PREFILL_CONV_LIBRARY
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
    logger.info_once("310P tiled prefill Conv1d active", scope="process")
    return torch.ops.prefill_310p_conv.conv_tile32(
        x.contiguous(),
        weight.contiguous(),
        state,
        offsets.contiguous(),
        slots.contiguous(),
        has_state.to(torch.int32).contiguous(),
    )


def store_prefill_checkpoint(state, slots, checkpoint, *, allow_index_copy):
    if (
        allow_index_copy
        and envs.VLLM_ASCEND_310P_PREFILL_GDN_CKPT_INDEX_COPY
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
