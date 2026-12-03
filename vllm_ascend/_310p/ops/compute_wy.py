# SPDX-License-Identifier: Apache-2.0
"""Load the AscendC WY preparation used by 310P chunk GDN."""

from pathlib import Path

import torch
from vllm.logger import logger

from vllm_ascend._310p.operator_libraries import load_operator_library, operators_registered


def load_compute_wy_library() -> Path | None:
    return load_operator_library("libreplayssm_310p_compute_wy.so", "replayssm_310p_compute_wy", "prepare")


def compute_wy_for_prefill(q, k, v, g, beta, chunk_size):
    """Return BHTD kernel inputs for supported shapes, otherwise defer to Torch."""
    if not operators_registered("replayssm_310p_compute_wy", "prepare"):
        return None
    if (
        q.device.type != "npu"
        or q.dtype != torch.float16
        or k.dtype != q.dtype
        or v.dtype != q.dtype
        or beta.dtype != q.dtype
        or g.dtype != torch.float32
        or chunk_size != 64
        or q.shape[0] > 32
        or v.shape[2] > 64
        or q.shape[-1] not in (64, 128)
        or v.shape[-1] not in (64, 128)
        or q.shape[2] <= 0
        or v.shape[2] <= 0
        or v.shape[2] % q.shape[2] != 0
        or q.shape[1] <= 0
        or q.shape[1] % chunk_size != 0
    ):
        logger.warning_once("310P compute WY is unavailable for this prefill shape or dtype. Using Torch WY.")
        return None
    return torch.ops.replayssm_310p_compute_wy.prepare(
        q.contiguous(), k.contiguous(), v.contiguous(), g.contiguous(), beta.contiguous(), chunk_size
    )
