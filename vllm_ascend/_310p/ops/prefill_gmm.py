# SPDX-License-Identifier: Apache-2.0
"""Optimized 310P3 W8A8 prefill GMM dispatch."""

from functools import lru_cache
from pathlib import Path

import torch
import torch_npu
from vllm.config import CUDAGraphMode
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import logger

from vllm_ascend._310p.operator_libraries import load_operator_library, operators_registered
from vllm_ascend.ascend_config import get_ascend_config

EXPERTS = 256
TOP_K = 8
MIN_ROWS = 1024
MAX_ROWS = 65536
FRACTAL_NZ = 29
ROUTING_PAYLOAD_WIDTH = 32
DECODE_VERIFY_ROWS = 384
# 63 six-position verify requests plus a 528-token prefill tail.
SMALL_MIXED_VERIFY_REQUESTS = 63
SMALL_MIXED_VERIFY_ROWS = SMALL_MIXED_VERIFY_REQUESTS * 6
SMALL_MIXED_PREFILL_ROWS = 528
SMALL_MIXED_ROWS = SMALL_MIXED_VERIFY_ROWS + SMALL_MIXED_PREFILL_ROWS
# The exact quantization kernel assigns each core whole blocks of eight FP32 scales.
SMALL_MIXED_PAD_ROWS = -SMALL_MIXED_ROWS % 8
# The measured pre-routing quantization and permutation cost amortizes at >=1024 tokens.
GMM1_MIN_PREFILL_TOKENS = 1024


def supports_rows(rows: int) -> bool:
    return MIN_ROWS <= rows <= MAX_ROWS and rows % TOP_K == 0


@lru_cache(maxsize=8)
def supports_device(device: torch.device) -> bool:
    return device.type == "npu" and torch.npu.get_device_name(device).startswith("Ascend310P3")


def target_prefill() -> bool:
    if torch.compiler.is_compiling() or not is_forward_context_available():
        return False
    context = get_forward_context()
    metadata = context.attn_metadata
    return (
        not getattr(context, "is_draft_model", False)
        and isinstance(metadata, dict)
        and any(getattr(layer_metadata, "num_prefills", 0) > 0 for layer_metadata in metadata.values())
        and not torch.npu.is_current_stream_capturing()
    )


def target_full_decode_b64(rows: int, *, enabled: bool) -> bool:
    """Allow the tested B64 target FULL shape with six verify positions."""
    if not enabled or rows != DECODE_VERIFY_ROWS or torch.compiler.is_compiling() or not is_forward_context_available():
        return False
    context = get_forward_context()
    descriptor = context.batch_descriptor
    return (
        not getattr(context, "is_draft_model", False)
        and context.cudagraph_runtime_mode == CUDAGraphMode.FULL
        and descriptor is not None
        and descriptor.uniform
        and descriptor.num_reqs == 64
        and descriptor.num_tokens == rows
    )


def supports_weights(weight: torch.Tensor, scale: torch.Tensor, *, k: int, n: int) -> bool:
    return (
        weight.shape == (EXPERTS, n, k)
        and weight.dtype == torch.int8
        and weight.device.type == "npu"
        and weight.is_contiguous()
        and weight.storage_offset() == 0
        and scale.shape == (EXPERTS, n)
        and scale.dtype == torch.float32
        and scale.device == weight.device
        and scale.is_contiguous()
        and scale.storage_offset() == 0
        and torch_npu.get_npu_format(weight) == FRACTAL_NZ
    )


def load_prefill_gmm_library() -> Path | None:
    return load_operator_library("libreplayssm_310p_prefill_gmm_torch.so", "replayssm_310p_prefill_gmm", "gmm1", "gmm2")


def load_prefill_route_library() -> Path | None:
    return load_operator_library("libprefill_310p_route_torch.so", "prefill_310p_route", "stable_reverse")


def load_small_mixed_prequant_library() -> Path | None:
    return load_operator_library("libreplayssm_310p_gmm1_exact_torch.so", "replayssm_310p_gmm1_exact", "prequant")


def prefill_gmm_available() -> bool:
    return operators_registered("replayssm_310p_prefill_gmm", "gmm1", "gmm2")


def prefill_gmm_ops():
    return torch.ops.replayssm_310p_prefill_gmm


def decode_gmm1_enabled(topk_ids: torch.Tensor) -> bool:
    return (
        topk_ids.shape == (DECODE_VERIFY_ROWS, TOP_K)
        and topk_ids.dtype == torch.int32
        and topk_ids.is_contiguous()
        and target_full_decode_b64(DECODE_VERIFY_ROWS, enabled=get_ascend_config().decode_probe_gmm1)
        and topk_ids.storage_offset() % TOP_K == 0
        and operators_registered("replayssm_310p_prefill_gmm", "gmm1_indexed")
        and operators_registered("prefill_310p_route", "stable_maps")
    )


def small_mixed_gmm1_enabled(topk_ids: torch.Tensor) -> bool:
    if (
        topk_ids.shape != (SMALL_MIXED_ROWS, TOP_K)
        or topk_ids.dtype != torch.int32
        or not topk_ids.is_contiguous()
        or topk_ids.storage_offset() % TOP_K != 0
        or not get_ascend_config().prefill_moe_exact_small_mixed
        or not operators_registered("replayssm_310p_prefill_gmm", "gmm1_indexed")
        or not operators_registered("prefill_310p_route", "stable_maps")
        or not operators_registered("replayssm_310p_gmm1_exact", "prequant")
        or not target_prefill()
    ):
        return False
    return any(
        getattr(metadata, "num_spec_decodes", 0) == SMALL_MIXED_VERIFY_REQUESTS
        and getattr(metadata, "num_spec_decode_tokens", 0) == SMALL_MIXED_VERIFY_ROWS
        and getattr(metadata, "num_prefills", 0) == 1
        and getattr(metadata, "num_prefill_tokens", 0) == SMALL_MIXED_PREFILL_ROWS
        for metadata in get_forward_context().attn_metadata.values()
    )


def quantize_gmm1_activations(hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # Match CANN 9.2.1 PhaseXDynamicQuant's FP32 scale and RINT order.
    values = hidden_states.float()
    scales = values.abs().amax(dim=1) * (1.0 / 127.0)
    inv_scales = scales.reciprocal().masked_fill(scales <= 1e-7, 0)
    return (values * inv_scales[:, None]).round().to(torch.int8), scales


def source_tokens_by_sorted_row(expanded_row_idx: torch.Tensor) -> torch.Tensor:
    """Invert routing v2 row_idx_type=0 and collapse the original top-8 dimension."""
    source_token = torch.arange(expanded_row_idx.numel(), device=expanded_row_idx.device, dtype=torch.int32) // TOP_K
    return torch.empty_like(source_token).scatter_(0, expanded_row_idx.to(torch.int64), source_token)


def prepare_prequantized(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return unique quantized tokens, sorted scales, and both routing maps."""
    decode_exact = decode_gmm1_enabled(topk_ids)
    mixed_exact = small_mixed_gmm1_enabled(topk_ids)
    if decode_exact or mixed_exact:
        if decode_exact:
            logger.info_once("310P decode GMM1 exact prequant and indexed routing active", scope="process")
            q, scales = quantize_gmm1_activations(hidden_states)
        else:
            logger.info_once("310P mixed GMM1 exact prequant and indexed routing active", scope="process")
            pad = hidden_states.new_zeros((SMALL_MIXED_PAD_ROWS, hidden_states.shape[1]))
            q, scales = torch.ops.replayssm_310p_gmm1_exact.prequant(torch.cat((hidden_states, pad)))
            q = q[:SMALL_MIXED_ROWS]
        reverse, groups, _, sorted_tokens = torch.ops.prefill_310p_route.stable_maps(topk_ids)
        if sorted_tokens is None:
            sorted_tokens = source_tokens_by_sorted_row(reverse)
        return q, scales.index_select(0, sorted_tokens), reverse, groups, sorted_tokens

    q, scales = torch_npu.npu_dynamic_quant(hidden_states)
    tokens = hidden_states.shape[0]
    sorted_tokens = None
    if (
        operators_registered("prefill_310p_route", "stable_reverse")
        and GMM1_MIN_PREFILL_TOKENS <= tokens <= MAX_ROWS // TOP_K
        and topk_ids.shape == (tokens, TOP_K)
        and topk_ids.dtype == torch.int32
        and topk_ids.device == hidden_states.device
        and topk_ids.is_contiguous()
        and topk_ids.storage_offset() % TOP_K == 0
        and supports_device(topk_ids.device)
        and target_prefill()
        and get_ascend_config().prefill_moe_route_metadata
    ):
        # The full-expert prequant route supplies valid expert IDs from top-k.
        route_ops = torch.ops.prefill_310p_route
        if hasattr(route_ops, "stable_maps"):
            source_to_sorted, groups, _, sorted_tokens = route_ops.stable_maps(topk_ids)
        else:
            source_to_sorted, groups, _ = route_ops.stable_reverse(topk_ids)
    else:
        # Request the routing metadata with the narrowest supported payload.
        _, source_to_sorted, groups, _ = torch_npu.npu_moe_init_routing_v2(
            hidden_states.new_zeros((tokens, ROUTING_PAYLOAD_WIDTH)),
            topk_ids,
            active_num=tokens * TOP_K,
            expert_num=EXPERTS,
            drop_pad_mode=0,
            active_expert_range=[0, EXPERTS],
            quant_mode=-1,
            row_idx_type=0,
        )
    if sorted_tokens is None:
        sorted_tokens = source_tokens_by_sorted_row(source_to_sorted)
    return q, scales.reshape(-1).index_select(0, sorted_tokens), source_to_sorted, groups, sorted_tokens


def dispatch_prequantized(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Materialize sorted activations for the contiguous GMM1 entry point."""
    q, scales, reverse, groups, sorted_tokens = prepare_prequantized(hidden_states, topk_ids)
    return q.index_select(0, sorted_tokens), scales, reverse, groups
