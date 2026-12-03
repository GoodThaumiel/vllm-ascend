# SPDX-License-Identifier: Apache-2.0
"""Activation layout ablation for the 310P3 prefill QKVZ projection."""

import torch
import torch_npu

from vllm_ascend._310p.ops.prefill_gmm import FRACTAL_NZ, supports_device, target_prefill
from vllm_ascend.ascend_config import get_ascend_config

FORMAT_ND = 2
PAD_ROW_SIZES = (6144, 8192)


def prepare_qkvz_input(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    if (
        x.ndim != 2
        or x.shape[1] != 2048
        or not 6144 <= x.shape[0] <= 8192
        or x.shape[0] % 16
        or weight.shape != (6144, 2048)
        or x.dtype != torch.float16
        or weight.dtype != torch.float16
        or x.device != weight.device
        or x.storage_offset() != 0
        or weight.storage_offset() != 0
        or not x.is_contiguous()
        or not weight.is_contiguous()
        or not supports_device(x.device)
        or not target_prefill()
    ):
        return x
    config = get_ascend_config()
    pad_row = config.prefill_qkvz_pad_row and x.shape[0] in PAD_ROW_SIZES
    if (
        not (pad_row or config.prefill_qkvz_nz)
        or torch_npu.get_npu_format(x) != FORMAT_ND
        or torch_npu.get_npu_format(weight) != FRACTAL_NZ
    ):
        return x
    if pad_row:
        return torch.cat((x, x.new_zeros((1, x.shape[1]))), dim=0)
    return torch_npu.npu_format_cast(x, FRACTAL_NZ)
