# SPDX-License-Identifier: Apache-2.0
"""Dispatch the optional 310P3 target-prefill Q RMSNorm."""

import math
from pathlib import Path

import torch
import torch_npu

from vllm_ascend._310p.operator_libraries import load_operator_library, operators_registered
from vllm_ascend._310p.ops.prefill_gmm import supports_device, target_prefill
from vllm_ascend.ascend_config import get_ascend_config

FORMAT_ND = 2


def load_prefill_q_norm_library() -> Path | None:
    return load_operator_library("libprefill_310p_q_norm.so", "prefill_310p_q_norm", "forward")


def prefill_q_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor | None:
    if (
        x.ndim != 3
        or x.shape[1:] != (8, 256)
        or not 4096 <= x.shape[0] <= 8192
        or x.dtype != torch.float16
        or weight.shape != (256,)
        or weight.dtype != x.dtype
        or weight.device != x.device
        or not math.isfinite(eps)
        or eps <= 0
        or not x.is_contiguous()
        or not weight.is_contiguous()
        or x.storage_offset() % 16
        or weight.storage_offset() % 16
        or not supports_device(x.device)
        or not target_prefill()
        or not operators_registered("prefill_310p_q_norm", "forward")
        or not get_ascend_config().prefill_attn_q_norm
        or torch_npu.get_npu_format(x) != FORMAT_ND
        or torch_npu.get_npu_format(weight) != FORMAT_ND
    ):
        return None
    y, _ = torch.ops.prefill_310p_q_norm.forward(x.view(-1, 256), weight, eps, 3)
    return y.view_as(x)
