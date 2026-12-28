# SPDX-License-Identifier: Apache-2.0
"""Narrow native FP16 output projection split for 310P3 mixed target batches."""

import torch
import torch_npu

from vllm_ascend._310p.ops.prefill_gmm import FRACTAL_NZ, supports_device, target_prefill
from vllm_ascend._310p.ops.prefill_qkvz import FORMAT_ND, has_mixed_target_rows, trace_prefill_projection
from vllm_ascend.ascend_config import get_ascend_config

OUTPUT_PROJ_SUFFIXES = (".linear_attn.out_proj", ".self_attn.o_proj")
SPLIT_ROWS = 4096
SPLIT_ROW_SIZES = (7600, 7616, 7824, 7848, 8000, 8064)
WIDTH = 2048


def split_prefill_output_projection(layer: torch.nn.Module, x: torch.Tensor) -> torch.Tensor | None:
    weight = layer.weight
    if (
        x.ndim != 2
        or x.shape[0] not in SPLIT_ROW_SIZES
        or x.shape[1] != WIDTH
        or weight.shape != (WIDTH, WIDTH)
        or x.dtype != torch.float16
        or weight.dtype != torch.float16
        or x.device != weight.device
        or x.storage_offset() != 0
        or weight.storage_offset() != 0
        or not x.is_contiguous()
        or not weight.is_contiguous()
        or not layer.prefix.endswith(OUTPUT_PROJ_SUFFIXES)
        or layer.bias is not None
        or layer.tp_size != 2
        or layer.custom_op is not None
        or not layer.input_is_parallel
        or not layer.reduce_results
        or not supports_device(x.device)
        or not target_prefill()
    ):
        return None
    config = get_ascend_config()
    if (
        not config.prefill_output_proj_split
        or not has_mixed_target_rows(x.shape[0])
        or torch_npu.get_npu_format(x) != FORMAT_ND
        or torch_npu.get_npu_format(weight) != FRACTAL_NZ
    ):
        return None

    gemm = torch.ops.vllm.unquantized_gemm
    output = (gemm(x[:SPLIT_ROWS], weight, None), gemm(x[SPLIT_ROWS:], weight, None))
    if config.dflash_timing_trace:
        hit = "gdn_out_split" if layer.prefix.endswith(".linear_attn.out_proj") else "attn_out_split"
        trace_prefill_projection(hit)
    # The caller reduces the complete rank-local output once, in original row order.
    return torch.cat(output, dim=0)
