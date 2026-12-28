# SPDX-License-Identifier: Apache-2.0
"""Serve adapter for the 310P ReplaySSM kernels."""

from pathlib import Path

import torch

from vllm_ascend._310p.dflash_config import DFLASH_MAX_DRAFT_TOKENS
from vllm_ascend._310p.operator_libraries import load_operator_library
from vllm_ascend.ops.replayssm.cache import replayssm_sd_enabled

VERIFY_TILE_V = 64
COMPACT_TILE_V = 32
CORES = 7
STATUS_VARIANT = 1
COMPACT_VARIANT = 1
METADATA_ALIGNMENT_BYTES = 32


def load_replayssm_sd_310p_ops() -> None:
    root = Path(__file__).resolve().parents[3]
    name = "libreplayssm_sd_310p_torch.so"
    fallback = root / "experimental/replayssm_sd_310p_ascendc/build" / name
    if load_operator_library(
        name, "replayssm_sd_310p", "cursor_", "verify_", "compact_", fallback=fallback
    ) is None:
        raise RuntimeError(f"310P ReplaySSM requires the packaged {name} or a development build at {fallback}")


def aligned_metadata_size(size: int, element_size: int) -> int:
    # The M200 kernels load and update complete 32-byte metadata blocks.
    alignment = METADATA_ALIGNMENT_BYTES // element_size
    return ((size + alignment - 1) // alignment) * alignment


def replay_token_gather(pack: torch.Tensor, rows: int, width: int) -> torch.Tensor:
    """Invert packed-to-dense indices. Invalid lanes may reuse input token zero."""
    gather = pack.new_zeros(rows * width)
    gather[pack] = torch.arange(pack.numel(), dtype=pack.dtype, device=pack.device)
    return gather


def replayssm_sd_310p_dispatch(speculative_config) -> tuple[int, int, int]:
    """Return the physical verify width, verify variant and compact variant."""
    width = speculative_config.num_speculative_tokens + 1
    if speculative_config.method == "dflash":
        if not 2 <= width <= DFLASH_MAX_DRAFT_TOKENS + 1:
            raise ValueError("310P ReplaySSM SD supports DFlash and DFlash2 with K=1–7")
        if width == 6:
            # The K=5 pilot uses the measured Cube verify and compact pair.
            return width, 2, 4
        physical_width = max(4, width + width % 2)
        return physical_width, 2 if physical_width in (4, 8) else STATUS_VARIANT, 2
    return width, STATUS_VARIANT, COMPACT_VARIANT


def initialize_replayssm_sd_310p(layer, vllm_config) -> None:
    layer.use_replayssm_sd = replayssm_sd_enabled(vllm_config)
    if not layer.use_replayssm_sd:
        return
    (
        layer._replayssm_sd_verify_width,
        layer._replayssm_sd_verify_variant,
        layer._replayssm_sd_compact_variant,
    ) = replayssm_sd_310p_dispatch(vllm_config.speculative_config)
    layer._replayssm_sd_full_decode_variant = None
    speculative = vllm_config.speculative_config
    if speculative.method == "dflash" and speculative.num_speculative_tokens == 5:
        options = vllm_config.additional_config or {}
        if options.get("decode_probe_replayssm_candidate_pairs", False):
            layer._replayssm_sd_full_decode_variant = 5
        elif options.get("decode_probe_replayssm_cube_history", False):
            layer._replayssm_sd_full_decode_variant = 4
    key_heads = layer.num_k_heads // layer.tp_size
    value_heads = layer.num_v_heads // layer.tp_size
    if (key_heads, value_heads) != (8, 16) or layer.head_k_dim != 128 or layer.head_v_dim != 128:
        raise ValueError("310P ReplaySSM SD pilot requires local GDN geometry HK=8, HV=16, DK=DV=128")
    rows = max(
        vllm_config.scheduler_config.max_num_seqs,
        vllm_config.compilation_config.max_cudagraph_capture_size or 0,
    )
    for name, tile in (
        ("_replayssm_sd_verify_status", COMPACT_TILE_V),
        ("_replayssm_sd_compact_status", COMPACT_TILE_V),
    ):
        layer.register_buffer(
            name,
            torch.empty(rows * value_heads * (layer.head_v_dim // tile), dtype=torch.int32, device=layer.A_log.device),
            persistent=False,
        )


def replayssm_sd_310p_decode(layer, query, key, value, g, beta, metadata) -> torch.Tensor:
    """Consume normalized q/k, verify the candidates and fold committed history."""
    slots = metadata.replayssm_sd_block_slots
    ring_slots = metadata.replayssm_sd_ring_slots
    positions = metadata.replayssm_sd_positions
    bases = metadata.replayssm_sd_bases
    rows = slots.numel()
    width = layer._replayssm_sd_verify_width
    uniform = value.shape[1] == rows * width
    pack = metadata.replayssm_sd_pack_indices

    def dense(tensor: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        flat = tensor.squeeze(0).to(dtype)
        if not uniform:
            flat = flat.index_select(0, metadata.replayssm_sd_token_gather)
        return flat.contiguous().view(rows, width, *flat.shape[1:])

    q, k, v, gate, rate = (
        dense(query, torch.float16),
        dense(key, torch.float16),
        dense(value, torch.float16),
        dense(g, torch.float32),
        dense(beta, torch.float16),
    )
    output = torch.empty_like(v)
    checkpoint = layer.kv_cache[1]
    rings = layer._replayssm_sd_d_ring, layer._replayssm_sd_k_ring, layer._replayssm_sd_g_ring
    tasks = rows * v.shape[2] * v.shape[3]
    ops = torch.ops.replayssm_sd_310p
    tile = VERIFY_TILE_V
    variant = layer._replayssm_sd_verify_variant
    if (
        layer._replayssm_sd_full_decode_variant is not None
        and uniform
        and rows == 64
        and metadata.num_prefills == 0
        and metadata.num_decodes == 0
    ):
        variant = layer._replayssm_sd_full_decode_variant
    ops.verify_(
        q,
        k,
        v,
        gate,
        rate,
        checkpoint,
        *rings,
        slots,
        positions,
        bases,
        metadata.replayssm_sd_lengths,
        output,
        layer._replayssm_sd_verify_status[: tasks // tile],
        layer.head_k_dim**-0.5,
        tile,
        CORES,
        ring_slots,
        variant,
    )
    ops.compact_(
        checkpoint,
        *rings,
        slots,
        positions,
        bases,
        metadata.replayssm_sd_flush,
        layer._replayssm_sd_compact_status[: tasks // COMPACT_TILE_V],
        COMPACT_TILE_V,
        CORES,
        ring_slots,
        layer._replayssm_sd_compact_variant,
    )
    output = output.flatten(0, 1)
    if not uniform:
        output = output.index_select(0, pack)
    return output.unsqueeze(0)
