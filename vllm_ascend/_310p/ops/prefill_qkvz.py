# SPDX-License-Identifier: Apache-2.0
"""Activation layout ablation for the 310P3 prefill QKVZ projection."""

import torch
import torch_npu
from vllm.forward_context import get_forward_context

from vllm_ascend._310p.ops.prefill_gmm import FRACTAL_NZ, supports_device, target_prefill
from vllm_ascend.ascend_config import get_ascend_config

FORMAT_ND = 2
PAD_ROW_SIZES = (6144, 8192)
# 310P3 TP2 mixed target projections validated with the real linear adapter.
# Larger 8000-row inputs regressed when padded.
MIXED_PAD_ROW_SIZES = (7552, 7600, 7616)


def has_mixed_target_rows(rows: int) -> bool:
    """Check the actual row count of a target prefill context."""
    return any(
        getattr(metadata, "num_prefills", 0) > 0
        and getattr(metadata, "num_spec_decodes", 0) > 0
        and getattr(metadata, "num_actual_tokens", 0) == rows
        for metadata in get_forward_context().attn_metadata.values()
    )


def trace_prefill_projection(name: str) -> None:
    hits = getattr(get_forward_context(), "prefill_projection_hits", None)
    if hits is not None:
        hits[name] = hits.get(name, 0) + 1


def prepare_qkvz_input(x: torch.Tensor, weight: torch.Tensor, *, tp_size: int | None = None) -> torch.Tensor:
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
    rows = x.shape[0]
    pad_row = config.prefill_qkvz_pad_row and (
        rows in PAD_ROW_SIZES or (tp_size == 2 and rows in MIXED_PAD_ROW_SIZES and has_mixed_target_rows(rows))
    )
    if (
        not (pad_row or config.prefill_qkvz_nz)
        or torch_npu.get_npu_format(x) != FORMAT_ND
        or torch_npu.get_npu_format(weight) != FRACTAL_NZ
    ):
        return x
    if pad_row:
        if getattr(config, "dflash_timing_trace", False):
            trace_prefill_projection("qkvz_pad")
        return torch.cat((x, x.new_zeros((1, x.shape[1]))), dim=0)
    return torch_npu.npu_format_cast(x, FRACTAL_NZ)
