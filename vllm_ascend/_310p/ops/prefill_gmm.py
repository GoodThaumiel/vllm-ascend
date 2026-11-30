# SPDX-License-Identifier: Apache-2.0
"""Opt-in 310P3 W8A8 prefill GMM dispatch."""

from functools import lru_cache
from pathlib import Path

import torch
import torch_npu
from vllm.forward_context import get_forward_context, is_forward_context_available

from vllm_ascend import envs

EXPERTS = 256
TOP_K = 8
MIN_ROWS = 1024
MAX_ROWS = 65536
FRACTAL_NZ = 29
ROUTING_PAYLOAD_WIDTH = 32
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


@lru_cache(maxsize=1)
def load_library(path: str):
    torch.ops.load_library(str(Path(path).resolve(strict=True)))
    ops = torch.ops.replayssm_310p_prefill_gmm
    if not hasattr(ops, "gmm1") or not hasattr(ops, "gmm2"):
        raise RuntimeError(f"310P prefill GMM operators were not registered by {path}")
    return ops


def prefill_gmm_ops():
    path = envs.VLLM_ASCEND_310P_PREFILL_GMM_LIBRARY
    if not path:
        raise RuntimeError("Set VLLM_ASCEND_310P_PREFILL_GMM_LIBRARY to the built Torch library")
    return load_library(path)


def source_tokens_by_sorted_row(expanded_row_idx: torch.Tensor) -> torch.Tensor:
    """Invert routing v2 row_idx_type=0 and collapse the original top-8 dimension."""
    source_token = torch.arange(expanded_row_idx.numel(), device=expanded_row_idx.device, dtype=torch.int32) // TOP_K
    return torch.empty_like(source_token).scatter_(0, expanded_row_idx.to(torch.int64), source_token)


def dispatch_prequantized(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize the unique tokens and permute activations and scale together."""
    q, scales = torch_npu.npu_dynamic_quant(hidden_states)
    # Request only the routing metadata with a narrow aligned FP16 payload.
    # In the full-expert dropless path every expanded row is assigned exactly once.
    tokens = hidden_states.shape[0]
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
    sorted_tokens = source_tokens_by_sorted_row(source_to_sorted)
    return (
        q.index_select(0, sorted_tokens),
        scales.reshape(-1).index_select(0, sorted_tokens),
        source_to_sorted,
        groups,
    )
