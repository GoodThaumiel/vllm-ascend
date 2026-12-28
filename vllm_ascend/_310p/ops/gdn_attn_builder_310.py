# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""310P RC GDN metadata builder.

Share request grouping and graph materialization, without building outputs
that are only consumed by the common GDN/KDA kernels.
"""

from __future__ import annotations

import torch
from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata
from vllm.v1.attention.backends.utils import PAD_SLOT_ID

from vllm_ascend._310p.ops.replayssm_sd import aligned_metadata_size, replay_token_gather, replayssm_sd_310p_dispatch
from vllm_ascend.ops.gdn_attn_builder import (
    AscendGDNAttentionBackend,
    AscendGDNAttentionMetadataBuilder,
)
from vllm_ascend.ops.replayssm.cache import (
    REPLAYSSM_SD_MAX_HISTORY,
    replayssm_sd_enabled,
    replayssm_sd_pack_indices,
    replayssm_sd_ring_capacity,
    replayssm_sd_ring_len,
)


class GDNAttentionMetadataBuilder310(AscendGDNAttentionMetadataBuilder):
    """310P overrides on top of :class:`AscendGDNAttentionMetadataBuilder`.

    310P consumes top-level non-spec fields and derives recurrent lengths in
    its kernel wrapper; it still uses the shared speculative conv metadata.
    """

    # The 310P conv kernel expects PAD_SLOT_ID, not a valid state block.
    _SPEC_GRAPH_PAD_SLOT_ID = PAD_SLOT_ID
    _USE_COMMON_KERNEL_METADATA = False

    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self.use_replayssm_sd = replayssm_sd_enabled(self.vllm_config)
        self.replayssm_buffer_len = self.vllm_config.cache_config.replayssm_buffer_len
        if self.use_replayssm_sd:
            sequence_index_capacity = self.spec_sequence_indices.numel()
            self.sd_ring_len = replayssm_sd_ring_len(self.replayssm_buffer_len, self.num_spec)
            self.sd_ring_capacity = replayssm_sd_ring_capacity(self.vllm_config)
            self.sd_write_pos = None
            self.sd_cache_base = None
            self.sd_is_flush = None
            self.sd_positions = self._allocate_replayssm_sd_rows(sequence_index_capacity, device)
            # Physical checkpoint blocks and request-owned ring slots have
            # separate address spaces, but share the same padded row order.
            self.sd_slots = torch.empty_like(self.sd_positions)
            self.sd_ring_slots = torch.empty_like(self.sd_positions)
            self.sd_bases = torch.empty_like(self.sd_positions)
            self.sd_flush = torch.empty_like(self.sd_positions)
            self.sd_lengths = torch.empty_like(self.sd_positions)
            self.sd_cursor_status = torch.empty_like(self.sd_positions)
            self.sd_pack_indices = torch.empty(
                sequence_index_capacity * (self.num_spec + 1), dtype=torch.int64, device=device
            )

    def _attach_replayssm_sd_metadata(
        self,
        m: CommonAttentionMetadata,
        attn_metadata: GDNAttentionMetadata,
        spec_sequence_masks_cpu: torch.Tensor | None,
        spec_sequence_indices: torch.Tensor | None,
    ) -> None:
        if not self.use_replayssm_sd or attn_metadata.num_spec_decodes == 0:
            return
        state_indices = attn_metadata.spec_state_indices_tensor
        accepted = attn_metadata.num_accepted_tokens
        query_start_loc = attn_metadata.spec_query_start_loc
        assert state_indices is not None and accepted is not None and query_start_loc is not None
        assert spec_sequence_masks_cpu is not None and spec_sequence_indices is not None
        rows = state_indices.size(0)
        if not self.vllm_config.cache_config.num_gpu_blocks:
            raise ValueError("ReplaySSM SD requires num_gpu_blocks before GDN metadata build")
        if self.sd_write_pos is None:
            self._allocate_replayssm_sd_cursor_state(state_indices.device)
        self.sd_slots[:rows].copy_(state_indices[:, 0])
        ring_slots_cpu = m.replayssm_sd_ring_slots_cpu
        if ring_slots_cpu is None:
            raise ValueError("ReplaySSM SD requires request-owned ring slots")
        selected_ring_slots = ring_slots_cpu[spec_sequence_masks_cpu]
        if not m.offload_dummy and bool((selected_ring_slots == 0).any()):
            raise ValueError("ReplaySSM SD active request has no independent ring slot")
        if selected_ring_slots.numel() > rows:
            raise ValueError("ReplaySSM SD ring slot count exceeds graph rows")
        self.sd_ring_slots[: selected_ring_slots.numel()].copy_(selected_ring_slots, non_blocking=True)
        if rows > selected_ring_slots.numel():
            self.sd_ring_slots[selected_ring_slots.numel() : rows].zero_()

        decode_base = m.replayssm_decode_base_cpu
        if decode_base is None:
            raise ValueError("ReplaySSM SD requires decode-base metadata for reset")
        context_lens = m.compute_num_computed_tokens()
        first_decode = (context_lens[: decode_base.numel()] == decode_base.to(context_lens.device)).to(torch.int8)
        reset = first_decode.index_select(0, spec_sequence_indices)
        if rows > reset.numel():
            reset = torch.cat((reset, reset.new_zeros(rows - reset.numel())))
        self.sd_lengths[:rows].copy_(query_start_loc[1 : rows + 1] - query_start_loc[:rows])
        cursor_accepted = accepted
        if m.replayssm_sd_cursor_accepted_cpu is not None:
            counts = m.replayssm_sd_cursor_accepted_cpu[spec_sequence_masks_cpu]
            cursor_accepted = counts.new_ones(rows)
            cursor_accepted[: counts.numel()].copy_(counts)
        self._advance_replayssm_sd_cursor(rows, cursor_accepted, reset)
        self.sd_positions[:rows].copy_(self.sd_write_pos.index_select(0, self.sd_ring_slots[:rows]))
        self.sd_bases[:rows].copy_(self.sd_cache_base.index_select(0, self.sd_ring_slots[:rows]))
        self.sd_flush[:rows].copy_(self.sd_is_flush.index_select(0, self.sd_ring_slots[:rows]).to(torch.int32))

        query_lens_cpu = torch.diff(m.query_start_loc_cpu)[spec_sequence_masks_cpu]
        pack = replayssm_sd_pack_indices(query_lens_cpu, self.num_spec + 1, self._replayssm_sd_physical_tokens())
        if pack.numel() != attn_metadata.num_spec_decode_tokens:
            raise ValueError("ReplaySSM SD token pack does not match speculative token count")
        self._stage_replayssm_sd_pack(pack, rows, attn_metadata)
        attn_metadata.replayssm_sd_slots = self.sd_slots[:rows]
        attn_metadata.replayssm_sd_block_slots = self.sd_slots[:rows]
        attn_metadata.replayssm_sd_ring_slots = self.sd_ring_slots[:rows]
        attn_metadata.replayssm_sd_positions = self.sd_positions[:rows]
        attn_metadata.replayssm_sd_bases = self.sd_bases[:rows]
        attn_metadata.replayssm_sd_flush = self.sd_flush[:rows]
        attn_metadata.replayssm_sd_lengths = self.sd_lengths[:rows]
        attn_metadata.replayssm_sd_cursor_status = self.sd_cursor_status[:rows]

    def _allocate_replayssm_sd_rows(self, capacity, device):
        # Pad physical storage, while passing logical row counts to the ABI.
        rows = aligned_metadata_size(capacity, 1)
        self.sd_accepted = torch.zeros(rows, dtype=torch.int32, device=device)
        self.sd_reset = torch.zeros(rows, dtype=torch.int8, device=device)
        width = self._replayssm_sd_physical_tokens()
        self.sd_token_gather = torch.empty(rows * width, dtype=torch.int64, device=device)
        return torch.zeros(rows, dtype=torch.int32, device=device)

    def _allocate_replayssm_sd_cursor_state(self, device):
        slots = self.sd_ring_capacity + 1
        self.sd_write_pos = torch.zeros(aligned_metadata_size(slots, 4), dtype=torch.int32, device=device)[:slots]
        self.sd_cache_base = torch.zeros(aligned_metadata_size(slots, 4), dtype=torch.int32, device=device)[:slots]
        self.sd_is_flush = torch.zeros(aligned_metadata_size(slots, 1), dtype=torch.int8, device=device)[:slots]

    def _advance_replayssm_sd_cursor(self, rows, accepted, reset):
        ring_slots = self.sd_ring_slots[:rows]
        padding = ring_slots == 0
        # Native conv retains PAD_SLOT_ID. Only the Replay ABI uses slot 0.
        self.sd_slots[:rows].masked_fill_(padding, 0)
        self.sd_lengths[:rows].masked_fill_(padding, 0)
        self.sd_accepted[:rows].copy_(accepted[:rows])
        self.sd_reset[:rows].copy_(reset)
        torch.ops.replayssm_sd_310p.cursor_(
            self.sd_write_pos,
            self.sd_cache_base,
            self.sd_is_flush,
            self.sd_accepted[:rows],
            ring_slots,
            self.sd_reset[:rows],
            self.sd_cursor_status[:rows],
            REPLAYSSM_SD_MAX_HISTORY,
            self.num_spec + 1,
            self.sd_ring_len,
        )

    def _replayssm_sd_physical_tokens(self) -> int:
        return replayssm_sd_310p_dispatch(self.vllm_config.speculative_config)[0]

    def _stage_replayssm_sd_pack(self, pack, rows, attn_metadata):
        self.sd_pack_indices[: pack.numel()].copy_(pack, non_blocking=True)
        attn_metadata.replayssm_sd_pack_indices = self.sd_pack_indices[: pack.numel()]
        attn_metadata.replayssm_sd_reset = self.sd_reset[:rows]
        attn_metadata.replayssm_sd_cursor_accepted = self.sd_accepted[:rows]
        width = self._replayssm_sd_physical_tokens()
        if pack.numel() == rows * width:
            return
        # Eager mixed and short decode windows use gather, avoiding 310P
        # index_copy_ / IndexPutV2 on the packed GDN tensors.
        gather = replay_token_gather(pack, rows, width)
        self.sd_token_gather[: gather.numel()].copy_(gather, non_blocking=True)
        attn_metadata.replayssm_sd_token_gather = self.sd_token_gather[: gather.numel()]

    def build(self, common_prefix_len, common_attn_metadata, *args, **kwargs):
        m = common_attn_metadata
        if self.use_replayssm_sd and not m.offload_dummy:
            # After preemption vLLM may recompute generated context as well
            # as the prompt. That context has to rebuild the checkpoint.
            decode_base = m.replayssm_decode_base_cpu
            seq_lens = m.seq_lens_cpu_upper_bound
            if decode_base is not None and seq_lens is not None and m.is_prefilling is not None:
                computed = seq_lens - torch.diff(m.query_start_loc_cpu)
                m = m.replace(is_prefilling=m.is_prefilling | (computed < decode_base))
        return super().build(common_prefix_len, m, *args, **kwargs)

    def _attach_mixed_prefill_host_offsets(
        self, attn_metadata: GDNAttentionMetadata, non_spec_offsets: torch.Tensor | None
    ) -> None:
        config = self.vllm_config
        if (
            not self.use_replayssm_sd
            or not (getattr(config, "additional_config", None) or {}).get("prefill_gdn_flat_cat", False)
            or getattr(config.scheduler_config, "async_scheduling", False)
            or getattr(config.speculative_config, "method", None) != "dflash"
            or self.num_spec != 5
            or attn_metadata.num_prefills != 1
            or attn_metadata.num_prefill_tokens not in (528, 1536)
            or attn_metadata.num_spec_decodes != 63
            or non_spec_offsets is None
            or non_spec_offsets.numel() != 2
        ):
            return
        # The shared ReplaySSM builder already caps each active window at K+1.
        if attn_metadata.num_spec_decode_tokens != attn_metadata.num_spec_decodes * (self.num_spec + 1):
            return
        # Own the CPU storage for this step. Chunk GDN treats the offsets as read-only.
        attn_metadata.non_spec_chunk_host_offsets = non_spec_offsets.to(dtype=torch.int64, copy=True)

    def _can_pad_spec_decode(self, graph_request_count: int, num_spec_decode_tokens: int) -> bool:
        # MTP token buffers can hold (1 + K) tokens per request. Do not apply
        # the common single-token limit to 310P concurrent spec replay.
        return (
            graph_request_count <= self.decode_cudagraph_max_bs
            and num_spec_decode_tokens <= self.spec_token_indx.numel()
        )


# Keep the name introduced by the 310P ACL graph padding patch so existing
# imports and tests from that patch continue to work after rebasing onto
# upstream/main, whose class name is GDNAttentionMetadataBuilder310.
AscendGDNAttentionMetadataBuilder310 = GDNAttentionMetadataBuilder310


class AscendGDNAttentionBackend310(AscendGDNAttentionBackend):
    @staticmethod
    def get_builder_cls() -> type[AscendGDNAttentionMetadataBuilder310]:
        return AscendGDNAttentionMetadataBuilder310
