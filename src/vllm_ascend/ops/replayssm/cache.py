# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""ReplaySSM cache contracts shared by config, metadata, and GDN dispatch."""

from __future__ import annotations

import heapq

import torch

REPLAYSSM_SD_310P_SPEC_TOKENS = (3, 7)
REPLAYSSM_SD_MAX_HISTORY = 16


def replayssm_sd_enabled(vllm_config) -> bool:
    """Ascend-only opt-in, applied after upstream vLLM config validation."""
    value = (getattr(vllm_config, "additional_config", None) or {}).get("replayssm_sd", False)
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.lower() in ("true", "false"):
        return value.lower() == "true"
    raise ValueError("additional_config.replayssm_sd must be a boolean")


def replayssm_sd_ring_capacity(vllm_config) -> int:
    """Number of request-owned ring slots, excluding reserved slot zero."""
    max_seqs = vllm_config.scheduler_config.max_num_seqs
    value = (getattr(vllm_config, "additional_config", None) or {}).get("replayssm_sd_ring_capacity")
    if value is None:
        value = max_seqs
    if isinstance(value, bool) or not isinstance(value, int) or value < max_seqs:
        raise ValueError(
            f"additional_config.replayssm_sd_ring_capacity must be an integer >= max_num_seqs ({max_seqs})"
        )
    return value


class ReplaySSMSDRingSlots:
    """Stable request identities for a fixed, request-owned ring allocation."""

    def __init__(self, capacity: int):
        if capacity < 1:
            raise ValueError("ReplaySSM SD ring capacity must be positive")
        self.capacity = capacity
        self._free = list(range(1, capacity + 1))
        heapq.heapify(self._free)
        self._by_request: dict[str, int] = {}

    def release(self, req_ids) -> None:
        for req_id in req_ids:
            slot = self._by_request.pop(req_id, None)
            if slot is not None:
                heapq.heappush(self._free, slot)

    def assign(self, req_ids) -> None:
        new_ids = [req_id for req_id in dict.fromkeys(req_ids) if req_id not in self._by_request]
        if len(new_ids) > len(self._free):
            raise RuntimeError(
                "ReplaySSM SD ring slots exhausted; increase additional_config.replayssm_sd_ring_capacity"
            )
        for req_id in new_ids:
            self._by_request[req_id] = heapq.heappop(self._free)

    def slots_for(self, req_ids: list[str]) -> list[int]:
        return [self._by_request[req_id] for req_id in req_ids]

    def slot_for(self, req_id: str) -> int:
        return self._by_request[req_id]

    def __len__(self) -> int:
        return len(self._by_request)


def replayssm_sd_ring_len(buffer_len: int, num_spec: int) -> int:
    max_tokens = num_spec + 1
    if buffer_len != REPLAYSSM_SD_MAX_HISTORY or not 1 <= num_spec <= REPLAYSSM_SD_310P_SPEC_TOKENS[-1]:
        raise ValueError("Ascend ReplaySSM SD requires buffer_len=16 and 1–7 draft tokens")
    return 1 << (buffer_len + max_tokens - 1).bit_length()


def replayssm_sd_pack_indices(
    query_lengths: torch.Tensor, max_tokens: int = 4, physical_tokens: int | None = None
) -> torch.Tensor:
    """Map packed tokens to request rows of the verify kernel's physical width."""
    if physical_tokens is None:
        physical_tokens = max_tokens
    if not 2 <= max_tokens <= physical_tokens <= REPLAYSSM_SD_310P_SPEC_TOKENS[-1] + 1:
        raise ValueError("ReplaySSM SD requires 2-8 logical tokens within the physical window")
    if query_lengths.device.type != "cpu" or query_lengths.dim() != 1:
        raise ValueError("ReplaySSM SD query lengths must be a CPU vector")
    if bool(((query_lengths < 1) | (query_lengths > max_tokens)).any()):
        raise ValueError(f"ReplaySSM SD query length must be in [1, {max_tokens}]")
    return torch.cat(
        [
            torch.arange(int(length), dtype=torch.int64) + row * physical_tokens
            for row, length in enumerate(query_lengths)
        ]
    )


def prepare_replayssm_decode_base_cpu(
    decode_base_cpu: torch.Tensor,
    *,
    is_dummy_run: bool,
) -> torch.Tensor:
    """Return the request ring origin used by Ascend attention metadata.

    Real execution must preserve the runner-owned pinned buffer. Graph warmup
    and capture use synthetic requests, so their ring origin is always zero
    and must not inherit stale request state from the input batch.
    """
    if decode_base_cpu.device.type != "cpu" or decode_base_cpu.dtype != torch.int32 or decode_base_cpu.dim() != 1:
        raise ValueError("ReplaySSM decode base must be a 1D CPU int32 tensor")
    if is_dummy_run:
        return torch.zeros_like(decode_base_cpu)
    return decode_base_cpu
