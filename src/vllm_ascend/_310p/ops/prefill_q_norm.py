# SPDX-License-Identifier: Apache-2.0
"""Dispatch the optional 310P3 target-prefill RMSNorm kernels."""

import math
from pathlib import Path

import torch
import torch_npu

from vllm_ascend._310p.operator_libraries import load_operator_library, operators_registered
from vllm_ascend._310p.ops.prefill_gmm import supports_device, target_prefill
from vllm_ascend.ascend_config import get_ascend_config

FORMAT_NCHW = 0
FORMAT_ND = 2


def load_prefill_q_norm_library() -> Path | None:
    return load_operator_library("libprefill_310p_q_norm.so", "prefill_310p_q_norm", "forward")


def load_prefill_hidden_norm_library() -> Path | None:
    return load_operator_library(
        "libprefill_310p_hidden_norm.so", "prefill_310p_hidden_norm", "forward", "with_residual"
    )


def load_prefill_gated_norm_library() -> Path | None:
    return load_operator_library("libprefill_310p_gated_norm.so", "prefill_310p_gated_norm", "forward")


def prefill_gdn_gated_norm(
    x: torch.Tensor, gate: torch.Tensor, weight: torch.Tensor, eps: float, *, folded: bool | None = None
) -> torch.Tensor | None:
    # Qwen GDN receives [Q, K, V, Z] from one projection. The gate still has
    # the full projection row pitch at this point.
    if not (
        x.ndim == 3
        and x.shape[1:] == (16, 128)
        and 4096 <= x.shape[0] <= 8192
        and gate.shape == x.shape
        and gate.stride() == (6144, 128, 1)
        and weight.shape == (128,)
        and supports_device(x.device)
        and operators_registered("prefill_310p_gated_norm", "forward")
        and target_prefill()
        and x.is_contiguous()
        and weight.is_contiguous()
        and all(
            t.dtype == torch.float16
            and t.device == x.device
            and t.storage_offset() % 16 == 0
            for t in (x, gate, weight)
        )
        and torch_npu.get_npu_format(x) in (FORMAT_NCHW, FORMAT_ND)
        and torch_npu.get_npu_format(gate) == FORMAT_ND
        and torch_npu.get_npu_format(weight) == FORMAT_ND
        and torch.finfo(torch.float32).tiny <= eps <= torch.finfo(torch.float32).max
    ):
        return None
    flat = x.view(-1, 128)
    ops = torch.ops.prefill_310p_gated_norm
    folded_op = getattr(ops, "forward_folded", None)
    if folded is True and folded_op is None:
        return None
    if folded is not False and folded_op is not None:
        gated = folded_op(flat, gate, weight, eps)
    else:
        normalized, _ = torch_npu.npu_rms_norm(flat, weight, eps)
        gated, _ = ops.forward(normalized, gate, weight, eps, 4)
    return gated.view_as(x)


def _supports_hidden_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> bool:
    return (
        x.ndim == 2
        and x.shape[1] == 2048
        and 4096 <= x.shape[0] <= 8192
        and x.dtype == torch.float16
        and weight.shape == (2048,)
        and weight.dtype == x.dtype
        and weight.device == x.device
        and math.isfinite(eps)
        and eps > 0
        and x.is_contiguous()
        and weight.is_contiguous()
        and x.storage_offset() % 16 == 0
        and weight.storage_offset() % 16 == 0
        and operators_registered("prefill_310p_hidden_norm", "forward", "with_residual")
        and supports_device(x.device)
        and target_prefill()
        and torch_npu.get_npu_format(x) == FORMAT_ND
        and torch_npu.get_npu_format(weight) == FORMAT_ND
    )


def prefill_hidden_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor | None:
    if not _supports_hidden_norm(x, weight, eps):
        return None
    ops = torch.ops.prefill_310p_hidden_norm
    if hasattr(ops, "forward_prefetch"):
        y, _ = ops.forward_prefetch(x, weight, eps)
    else:
        y, _ = ops.forward(x, weight, eps, 8, True)
    return y


def prefill_add_hidden_norm(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor] | None:
    if not (
        _supports_hidden_norm(x, weight, eps)
        and residual.shape == x.shape
        and residual.dtype == x.dtype
        and residual.device == x.device
        and residual.is_contiguous()
        and residual.storage_offset() % 16 == 0
        and torch_npu.get_npu_format(residual) == FORMAT_ND
    ):
        return None
    ops = torch.ops.prefill_310p_hidden_norm
    if hasattr(ops, "with_residual_prefetch"):
        y, _, summed = ops.with_residual_prefetch(x, residual, weight, eps)
    else:
        y, _, summed = ops.with_residual(x, residual, weight, eps, True)
    return y, summed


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
