# SPDX-License-Identifier: Apache-2.0
"""Fixed-K MRv1 DFlash and DFlash2 for 310P."""

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch_npu
from vllm.config import CUDAGraphMode
from vllm.distributed import get_tensor_model_parallel_rank
from vllm.logger import logger
from vllm.v1.attention.backends.utils import CommonAttentionMetadata

from vllm_ascend._310p.attention.dflash_splitfuse import DFlashSplitFuse310, draft_kv_group_order
from vllm_ascend._310p.dflash_config import (
    DFLASH_MAX_DRAFT_TOKENS,
    DFLASH_MRV1_LOADING,
    DFLASH_QUERY_DMA_LANES,
    dflash_prefix_align_enabled,
    draft_context_slots,
    pack_query_lanes,
    retained_page_range,
    uniform_draft_handoff_fits,
    usable_decode_sizes,
    validate_packed_context,
)
from vllm_ascend._310p.dflash_handoff import (
    accepted_draft_anchor,
    compact_draft_pages,
    greedy_selector_tokens,
    normalize_draft_block_table,
)
from vllm_ascend._310p.operator_libraries import load_operator_library, operators_registered
from vllm_ascend.ascend_forward_context import set_ascend_forward_context
from vllm_ascend.attention.attention_v1 import AscendAttentionState, AscendMetadata
from vllm_ascend.compilation.acl_graph import ACLGraphWrapper
from vllm_ascend.spec_decode.dflash2_proposer import is_dflash2_draft
from vllm_ascend.spec_decode.dflash_proposer import AscendDflashProposer

QUERY_FIELDS = 6
REQUEST_INFO = 5
INVALID_DRAFT_TOKEN = -2


@dataclass(frozen=True)
class DraftKVGroup:
    gid: int
    page_size: int
    page_count: int
    table_width: int
    null_pages: int
    window: int | None
    causal: bool


@dataclass
class FullDraftInputs:
    offsets: torch.Tensor
    positions: torch.Tensor
    sampled: torch.Tensor
    tables: torch.Tensor
    page_columns: torch.Tensor
    hidden: torch.Tensor
    query: torch.Tensor
    context: torch.Tensor
    raw_tables: tuple[torch.Tensor, ...] = ()
    table_counts: torch.Tensor | None = None
    table_padding: tuple[torch.Tensor, ...] = ()


class DFlashRotary310(nn.Module):
    """Use drafter frequencies with descriptor-owned query cosine/sine."""

    dflash_310p = True

    def __init__(self, rope) -> None:
        super().__init__()
        if rope.head_size not in (128, 256) or rope.rotary_dim != rope.head_size:
            raise ValueError("310P DFlash currently requires full 128/256-wide RoPE")
        if rope.head_size == 256 and not rope.is_neox_style:
            raise ValueError("310P width-256 draft RoPE requires NeoX layout")
        self.rope = rope
        self.query_tables = None

    def tables(self, positions, dtype):
        cos, sin = self.rope.cos_sin_cache.index_select(0, positions.to(torch.int32)).to(dtype).chunk(2, dim=-1)
        if self.rope.is_neox_style:
            cos, sin = [torch.cat((part, part), dim=-1) for part in (cos, sin)]
        else:
            cos, sin = [part.repeat_interleave(2, dim=-1) for part in (cos, sin)]
        return tuple(part.contiguous().view(1, positions.numel(), 1, self.rope.head_size) for part in (cos, sin))

    def forward(self, positions, query, key):
        cos, sin = self.query_tables if self.query_tables is not None else self.tables(positions, query.dtype)
        if self.rope.head_size == 256:
            # CANN 9.2.1 ApplyRotaryPosEmb on M200 rejects width 256.
            # NeoX pairs channels i and i+128 across the two halves.
            def rotate(x):
                heads = x.view(1, positions.numel(), -1, 256)
                left, right = heads.chunk(2, -1)
                return (heads * cos + torch.cat((-right, left), dim=-1) * sin).view_as(x)

            return rotate(query), rotate(key)
        query_rot, key_rot = torch_npu.npu_apply_rotary_pos_emb(
            query.contiguous().view(1, positions.numel(), -1, self.rope.head_size),
            key.contiguous().view(1, positions.numel(), -1, self.rope.head_size),
            cos,
            sin,
            rotary_mode="half" if self.rope.is_neox_style else "interleave",
        )
        return query_rot.view_as(query), key_rot.view_as(key)


class AscendDFlashProposer310(AscendDflashProposer):
    """The 35B TP2 pilot with a per-service DFlash proposal width."""

    def __init__(self, vllm_config, device, runner):
        super().__init__(vllm_config, device, runner)
        spec = self.speculative_config
        parallel = vllm_config.parallel_config
        cache = vllm_config.cache_config
        mode = vllm_config.compilation_config.cudagraph_mode
        from vllm_ascend._310p.qwen4_config import QWEN4_ARCHITECTURES

        qwen4 = vllm_config.model_config.architecture in QWEN4_ARCHITECTURES
        self.store_context_on_skip = dflash_prefix_align_enabled(spec, cache)
        if cache.enable_prefix_caching and not self.store_context_on_skip:
            raise ValueError("310P DFlash prefix caching requires --mamba-cache-mode align")
        if self.store_context_on_skip and (
            not vllm_config.scheduler_config.enable_chunked_prefill
            or self.max_model_len > spec.draft_model_config.max_model_len
        ):
            raise ValueError(
                "310P DFlash prefix caching requires chunked prefill and a drafter covering the target model length"
            )
        if (
            not 1 <= spec.num_speculative_tokens <= DFLASH_MAX_DRAFT_TOKENS
            or spec.draft_sample_method != "greedy"
            or spec.disable_padded_drafter_batch
            or spec.draft_tensor_parallel_size != parallel.tensor_parallel_size
            or (parallel.tensor_parallel_size != 2 and not qwen4)
            or parallel.pipeline_parallel_size != 1
            or parallel.data_parallel_size != 1
            or parallel.enable_expert_parallel
            or self.dcp_size != 1
            or parallel.prefill_context_parallel_size != 1
            or self.uses_mrope
            or self.use_async_scheduling
            or self.dynamic_spec is not None
            or self.dtype != torch.float16
            or cache.use_replayssm
            or mode not in (CUDAGraphMode.NONE, CUDAGraphMode.FULL_DECODE_ONLY)
            or (mode == CUDAGraphMode.FULL_DECODE_ONLY and not self.use_cuda_graph)
        ):
            raise ValueError("310P DFlash L2 requires text FP16, K=1–7, greedy, TP2 and MRv1; see LEVEL2.md")
        self.query_width = self.num_speculative_tokens + 1
        self.use_dflash2_selector = is_dflash2_draft(spec)
        additional_config = vllm_config.additional_config or {}
        self.device_handoff_enabled = self.use_dflash2_selector or additional_config.get(
            "dflash_device_handoff", False
        )
        self.reuse_target_block_tables = bool(additional_config.get("dflash_target_handoff", False))
        self.fuse_sampled_prepare = bool(additional_config.get("dflash_fuse_sampled_prepare", False))
        self.prepare_target_inputs = bool(additional_config.get("dflash_prepare_target_inputs", False))
        if self.use_dflash2_selector:
            self.selector_top_k = int(spec.draft_model_config.hf_config.dflash_config["selector_top_k"])
        self._full_draft_buffers: dict[int, FullDraftInputs] = {}
        self._full_draft_hidden = None
        self._capture_full_draft = False
        self._groups: tuple[DraftKVGroup, ...] = ()
        self._batch_buffers = {}
        self._rope = None
        self._draft_route_logged = set()
        self._selector_route_logged = set()
        self._wide_residual = qwen4 and self.use_dflash2_selector and additional_config.get(
            "qwen4_dflash2_fp32_residual", True
        )
        self.precision_audit = None
        self._audit_requested = bool(additional_config.get("dflash_precision_audit", False))
        if self._audit_requested and not (qwen4 and self.use_dflash2_selector):
            raise ValueError("dflash_precision_audit requires Qwen4 DFlash2")

    def can_propose_device_draft(self, batch_desc, common_attn_metadata, spec_decode_metadata):
        if not self.device_handoff_enabled or common_attn_metadata is None or spec_decode_metadata is None:
            return False
        if batch_desc is not None and getattr(self.runner, "_dflash_target_graph", None) == batch_desc:
            return True
        if not self.reuse_target_block_tables or self._full_draft_hidden is None:
            return False
        prefilling = common_attn_metadata.is_prefilling
        if common_attn_metadata.attn_state != AscendAttentionState.SpecDecoding or (
            prefilling is not None and bool(prefilling.any())
        ):
            return False
        return uniform_draft_handoff_fits(
            common_attn_metadata.num_reqs,
            common_attn_metadata.num_actual_tokens,
            spec_decode_metadata.num_draft_tokens,
            self.query_width,
            self._full_draft_hidden.shape[0],
        )

    def validate_draft_token_ids(self, drafts):
        if self.device_handoff_enabled and any(ids and ids[0] == INVALID_DRAFT_TOKEN for ids in drafts):
            raise RuntimeError("310P DFlash draft graph rejected invalid KV metadata")

    def _get_model(self):
        token = DFLASH_MRV1_LOADING.set(True)
        try:
            return super()._get_model()
        finally:
            DFLASH_MRV1_LOADING.reset(token)

    def _maybe_share_lm_head(self, model):
        if self.use_dflash2_selector:
            if getattr(self.model, "draft_id_to_target_id", None) is not None:
                raise ValueError("310P DFlash2 requires the full target vocabulary")
            self.model.has_own_lm_head = False
        super()._maybe_share_lm_head(model)

    def load_model(self, model):
        super().load_model(model)
        core = self.model.model
        if not hasattr(core, "_num_attn_layers"):
            core._build_fused_kv_buffers()
        # Context KV and query forward must both use the draft's own frequencies.
        # _build_fused_kv_buffers has already saved the original RoPE metadata.
        self._rope = DFlashRotary310(core.layers[0].self_attn.rotary_emb)
        self._rope.rope.cos_sin_cache = self._rope.rope.cos_sin_cache.to(device=self.device, dtype=self.dtype)
        for layer in core.layers:
            if layer.self_attn.rotary_emb is not self._rope.rope:
                raise ValueError("310P DFlash requires one RoPE configuration across draft layers")
            layer.self_attn.rotary_emb = self._rope

        if self._wide_residual:
            from vllm_ascend._310p.dflash_residual import enable_fp32_residual

            enable_fp32_residual(core)
            logger.info("310P Qwen4 DFlash2 FP32 residual and output conv active, MLP up scale=1/64")

        if self._audit_requested and get_tensor_model_parallel_rank() == 0:
            from vllm_ascend._310p.dflash_precision import DraftPrecisionAudit

            self.precision_audit = DraftPrecisionAudit(self)
            logger.info(
                "Q4_DFLASH_AUDIT enabled taps=%s mask=%s lanes=%d",
                core.config.eagle_aux_hidden_state_layer_ids, self.parallel_drafting_token_id, self.query_width,
            )

    def initialize_attn_backend(self, kv_cache_config, kernel_block_sizes=None):
        core = self.model.model
        layers = list(core.layers)
        names = self.model.get_draft_kv_cache_layer_names()
        gids, self._layer_group_indices = draft_kv_group_order(
            names, [group.layer_names for group in kv_cache_config.kv_cache_groups]
        )
        if len(gids) > 2:
            raise ValueError("310P DFlash supports up to two physical draft KV groups")
        groups: list[DraftKVGroup | None] = [None] * len(gids)
        static_context = self.vllm_config.compilation_config.static_forward_context
        for layer, name, index in zip(layers, names, self._layer_group_indices):
            gid = gids[index]
            table = self.runner.input_batch.block_table[gid]
            key_cache = static_context[name].kv_cache[0]
            if key_cache.dtype != torch.float16 or key_cache.shape[-2] != table.block_size:
                raise ValueError(f"310P DFlash cache and page-table layout disagree for {name}")
            group = DraftKVGroup(
                gid,
                table.block_size,
                key_cache.shape[0],
                table.block_table.np.shape[1],
                table.blocks_per_phys_block,
                layer.self_attn.sliding_window,
                layer.self_attn.causal,
            )
            if groups[index] is not None and groups[index] != group:
                raise ValueError(f"310P DFlash layers in KV group {gid} have incompatible attention layouts")
            groups[index] = group
        self._groups = tuple(group for group in groups if group is not None)
        self.kv_cache_gid = gids[0]
        self.block_size = self._groups[0].page_size
        if self.use_cuda_graph:
            sizes = usable_decode_sizes(
                self.vllm_config.compilation_config.cudagraph_capture_sizes,
                self.max_batch_size,
                self.max_num_tokens,
                self.query_width,
            )
            if not sizes:
                raise ValueError(
                    f"310P DFlash FULL_DECODE_ONLY needs a usable capture size divisible by {self.query_width}"
                )
            logger.info("310P DFlash exact capture token sizes: %s", sorted(sizes))
            if self.device_handoff_enabled:
                hidden_size = core.fc.input_size if core.use_aux_hidden_state else self.hidden_size
                self._full_draft_hidden = torch.zeros((max(sizes), hidden_size), dtype=self.dtype, device=self.device)
        library = None
        if not operators_registered("dflash_310p", "prepare_"):
            library = load_operator_library("libdflash_310p_torch.so", "dflash_310p", "prepare_")
            if library is None:
                raise FileNotFoundError("Build experimental/dflash_310p_ascendc or install the 310P3 operator bundle")
        required = []
        if self.device_handoff_enabled and self.use_cuda_graph:
            required.append("mask_copy_")
            if self.fuse_sampled_prepare:
                required.append("prepare_sampled_")
        if self.prepare_target_inputs:
            required.append("prepare_target_")
        missing = [op for op in required if not operators_registered("dflash_310p", op)]
        if missing:
            source = library or "previously registered dflash_310p operators"
            raise RuntimeError(
                f"310P DFlash missing {', '.join(missing)} from {source}. "
                "Rebuild experimental/dflash_310p_ascendc and restart the workers."
            )
        self._context_capacity = (self.max_num_tokens + 7) // 8 * 8
        self._positions_in = torch.empty(self._context_capacity, dtype=torch.int32, device=self.device)
        self._context_out = torch.empty(
            (len(gids), 2, self._context_capacity),
            dtype=torch.int32,
            device=self.device,
        )
        self._group_info = torch.tensor(
            [[group.page_size, group.page_count, 0, 0, 0, 0, 0, 0] for group in self._groups],
            dtype=torch.int32,
            device=self.device,
        )
        logger.info(
            "310P DFlash MRv1 draft KV groups rank=%d groups=%s", get_tensor_model_parallel_rank(), self._groups
        )

    def _buffers(self, rows):
        if rows not in self._batch_buffers:
            caches = []
            for group in self._groups:
                attention = DFlashSplitFuse310(
                    rows=rows,
                    query_width=self.query_width,
                    table_width=group.table_width,
                    page_size=group.page_size,
                    device=self.device,
                    causal=group.causal,
                    window=group.window,
                )
                slots = torch.empty(rows * self.query_width, dtype=torch.int32, device=self.device)
                metadata = AscendMetadata(num_actual_tokens=rows * self.query_width, slot_mapping=slots)
                metadata.dflash_splitfuse = attention
                caches.append(metadata)
            metadata_by_layer = {
                name: caches[index]
                for name, index in zip(self.model.get_draft_kv_cache_layer_names(), self._layer_group_indices)
            }
            rope_tables = tuple(
                torch.empty(
                    (1, rows * self.query_width, 1, self._rope.rope.head_size), dtype=self.dtype, device=self.device
                )
                for _ in range(2)
            )
            self._batch_buffers[rows] = caches, metadata_by_layer, rope_tables
        return self._batch_buffers[rows]

    def _full_inputs(self, rows):
        if rows not in self._full_draft_buffers:
            count = rows * self.query_width
            aligned = (count + 7) // 8 * 8
            table_width = max(group.table_width for group in self._groups)
            assert self._full_draft_hidden is not None
            options = dict(dtype=torch.int32, device=self.device)
            raw_tables, table_padding = (), ()
            table_counts = None
            if self.reuse_target_block_tables:
                raw_tables = tuple(torch.empty((rows, group.table_width), **options) for group in self._groups)
                table_counts = torch.empty((len(self._groups), rows), **options)
                table_padding = tuple(
                    torch.full((rows, table_width - group.table_width), -1, **options)
                    for group in self._groups
                )
            self._full_draft_buffers[rows] = FullDraftInputs(
                offsets=torch.arange(rows + 1, **options) * self.query_width,
                positions=torch.zeros(aligned, **options),
                sampled=torch.full((rows, self.query_width), -1, **options),
                tables=torch.empty((len(self._groups), rows, table_width), **options),
                page_columns=torch.arange(table_width, **options),
                hidden=self._full_draft_hidden[:count],
                query=torch.empty((len(self._groups), rows, QUERY_FIELDS, DFLASH_QUERY_DMA_LANES), **options),
                context=torch.empty((len(self._groups), 2, aligned), **options),
                raw_tables=raw_tables,
                table_counts=table_counts,
                table_padding=table_padding,
            )
        return self._full_draft_buffers[rows]

    def _upload_full_tables(self, inputs, tables):
        width = inputs.tables.shape[-1]
        host = torch.stack([torch.nn.functional.pad(table, (0, width - table.shape[1]), value=-1) for table in tables])
        inputs.tables.copy_(host.pin_memory(), non_blocking=True)

    @staticmethod
    def _stage_full_hidden_states(dest, source, count):
        if isinstance(source, (tuple, list)):
            torch.cat([hidden[:count] for hidden in source], dim=-1, out=dest)
        else:
            dest.copy_(source[:count])

    def _stage_target_block_tables(self, inputs, rows):
        assert inputs.table_counts is not None
        counts = []
        for dest, group in zip(inputs.raw_tables, self._groups):
            block_table = self.runner.input_batch.block_table[group.gid]
            # The target already committed every group to the current stream.
            dest.copy_(block_table.get_device_tensor(rows))
            counts.append(block_table.num_blocks_per_row[:rows])
        host_counts = torch.from_numpy(np.stack(counts)).pin_memory()
        inputs.table_counts.copy_(host_counts, non_blocking=True)

    def _full_block_tables(self, inputs):
        if inputs.table_counts is None:
            return inputs.tables
        packed = []
        for index, group in enumerate(self._groups):
            table = normalize_draft_block_table(
                inputs.raw_tables[index],
                inputs.table_counts[index],
                inputs.page_columns[:group.table_width],
                group.null_pages,
            )
            if inputs.table_padding[index].shape[1]:
                table = torch.cat((table, inputs.table_padding[index]), dim=1)
            packed.append(table)
        return torch.stack(packed)

    def _prepare_full_draft(self, num_input_tokens):
        rows = num_input_tokens // self.query_width
        inputs = self._full_inputs(rows)
        block_tables = self._full_block_tables(inputs)
        vocab_size = self.runner.input_batch.vocab_size
        if self.fuse_sampled_prepare:
            torch.ops.dflash_310p.prepare_sampled_(
                inputs.sampled, inputs.positions, block_tables, self._group_info, inputs.query, inputs.context,
                self.num_speculative_tokens, self.max_model_len, self.parallel_drafting_token_id, vocab_size,
            )
        else:
            anchors, rejected = accepted_draft_anchor(inputs.sampled, vocab_size)
            zero = torch.zeros_like(anchors)
            requests = torch.stack((
                inputs.offsets[:-1], inputs.offsets[1:], rejected, anchors, zero, zero, zero, zero,
            ), dim=1)
            torch.ops.dflash_310p.prepare_(
                requests, inputs.positions, block_tables, self._group_info, inputs.query, inputs.context,
                self.num_speculative_tokens, self.max_model_len, self.parallel_drafting_token_id, False,
            )
        self.input_ids[:num_input_tokens].copy_(pack_query_lanes(inputs.query[0, :, 0], self.query_width))
        self.positions[:num_input_tokens].copy_(pack_query_lanes(inputs.query[0, :, 1], self.query_width))

        caches, _, rope_tables = self._buffers(rows)
        invalid = (inputs.query[:, :, REQUEST_INFO, 3] != 0).any(dim=0)
        packed_groups = []
        for index, (group, metadata) in enumerate(zip(self._groups, caches)):
            lengths = inputs.query[index, :, REQUEST_INFO, 2].contiguous()
            table = block_tables[index, :, :group.table_width]
            lengths, table, bad_page = compact_draft_pages(
                lengths, table, inputs.page_columns[:group.table_width], self.query_width,
                group.page_size, group.window, group.null_pages, group.page_count,
            )
            invalid = invalid | bad_page
            packed_groups.append((metadata, lengths, table))

        # Null pages are readable. Guard every store and use a safe null query
        # length on malformed rows, then report the error with the draft IDs.
        invalid_lanes = invalid[:, None].expand(-1, self.query_width).reshape(-1)
        for index, (metadata, lengths, table) in enumerate(packed_groups):
            slots = pack_query_lanes(inputs.query[index, :, 2], self.query_width)
            metadata.slot_mapping.copy_(torch.where(invalid_lanes, -1, slots))
            metadata.dflash_splitfuse.refresh_graph(
                torch.where(invalid, self.query_width, lengths),
                torch.where(invalid[:, None], 0, table),
            )
        context_slots = [
            torch.where(invalid_lanes, -1, inputs.context[index, 1, :num_input_tokens])
            for index in self._layer_group_indices
        ]
        context = self.model.combine_hidden_states(inputs.hidden)
        self.model.precompute_and_store_context_kv(context, inputs.context[0, 0, :num_input_tokens], context_slots)
        for target, source in zip(rope_tables, self._rope.tables(self.positions[:num_input_tokens], self.dtype)):
            target.copy_(source)
        self._rope.query_tables = rope_tables
        return invalid

    def _host_tables(self, rows):
        tables = []
        for group in self._groups:
            block_table = self.runner.input_batch.block_table[group.gid]
            table = block_table.block_table.np[:rows].copy()
            allocated = np.arange(group.table_width)[None, :] < block_table.num_blocks_per_row[:rows, None]
            table[~allocated] = -1
            # A physical null block may have been split into multiple kernel pages.
            table[(table >= 0) & (table < group.null_pages)] = 0
            tables.append(torch.from_numpy(table))
        return tables

    def _prepare(self, cad: CommonAttentionMetadata, positions, next_token_ids, rejected, tables):
        rows = cad.num_reqs
        count = positions.shape[-1]
        if positions.ndim == 2:
            # The target VL-shaped wrapper replicates text positions across axes.
            positions = positions[0]
        if positions.ndim != 1 or count > self._context_capacity:
            raise ValueError("310P DFlash expects packed text positions within the allocated context capacity")
        validate_packed_context(cad.query_start_loc_cpu[: rows + 1].tolist(), rows, count)
        reject = torch.zeros_like(next_token_ids) if rejected is None else rejected
        starts = cad.query_start_loc[:rows].to(torch.int32)
        ends = cad.query_start_loc[1 : rows + 1].to(torch.int32)
        request = torch.stack(
            (
                starts,
                ends,
                reject[:rows].to(torch.int32),
                next_token_ids[:rows].to(torch.int32),
                starts,
                starts,
                starts,
                starts,
            ),
            dim=1,
        )
        self._positions_in[:count].copy_(positions.to(torch.int32).contiguous())
        width = max(table.shape[1] for table in tables)
        padded = [torch.nn.functional.pad(table, (0, width - table.shape[1]), value=-1) for table in tables]
        block_tables = torch.stack(padded).to(self.device)
        query = torch.empty(
            (len(tables), rows, QUERY_FIELDS, DFLASH_QUERY_DMA_LANES), dtype=torch.int32, device=self.device
        )
        torch.ops.dflash_310p.prepare_(
            request,
            self._positions_in,
            block_tables,
            self._group_info,
            query,
            self._context_out,
            self.num_speculative_tokens,
            self.max_model_len,
            self.parallel_drafting_token_id,
            False,
        )
        self.runner._trace_dflash("draft_prepare_readback_begin")
        query_host = query.cpu()
        self.runner._trace_dflash("draft_prepare_readback_end")
        if torch.any(query_host[:, :, REQUEST_INFO, 3] != 0):
            raise RuntimeError(f"310P DFlash invalid prepared metadata: {query_host[:, :, REQUEST_INFO, 3].tolist()}")
        return query_host

    def _stage(self, prepared, tables):
        rows = prepared.shape[1]
        total = rows * self.query_width
        caches, _, rope_tables = self._buffers(rows)
        self.input_ids[:total].copy_(pack_query_lanes(prepared[0, :, 0], self.query_width))
        self.positions[:total].copy_(pack_query_lanes(prepared[0, :, 1], self.query_width))
        for index, metadata in enumerate(caches):
            group = self._groups[index]
            lengths = prepared[index, :, REQUEST_INFO, 2].contiguous()
            table = tables[index].clone()
            for row, length in enumerate(lengths.tolist()):
                earliest, latest = retained_page_range(length, self.query_width, group.page_size, group.window)
                retained = table[row, earliest:latest].clone()
                if (
                    retained.numel() != latest - earliest
                    or torch.any(retained < group.null_pages)
                    or torch.any(retained >= group.page_count)
                ):
                    raise RuntimeError(f"310P DFlash invalid visible KV page in group {group.gid}, row {row}")
                table[row].zero_()
                table[row, : retained.numel()].copy_(retained)
                lengths[row] -= earliest * group.page_size
            metadata.slot_mapping.copy_(pack_query_lanes(prepared[index, :, 2], self.query_width))
            metadata.dflash_splitfuse.refresh(lengths, table)
        for target, source in zip(rope_tables, self._rope.tables(self.positions[:total], self.dtype)):
            target.copy_(source)

    def _store_context(self, hidden_states, positions, slots):
        context = self.model.combine_hidden_states(hidden_states)
        with set_ascend_forward_context(
            None, self.vllm_config, num_tokens=context.shape[0], is_draft_model=True, skip_compiled=True
        ):
            self.model.precompute_and_store_context_kv(context, positions, slots)

    def _store_context_without_drafting(self, cad, positions, rejected, hidden_states):
        # At the length limit there may be no allocated query pages. Only
        # resolve slots for target tokens already evaluated in this forward.
        host_positions = (positions[0] if positions.ndim == 2 else positions).cpu()
        rows = cad.num_reqs
        count = host_positions.numel()
        offsets = cad.query_start_loc_cpu[: rows + 1].to(torch.int64)
        validate_packed_context(offsets.tolist(), rows, count)
        token_indices = torch.arange(count)
        row_indices = torch.bucketize(token_indices, offsets[1:], right=True)
        ends = offsets[1:]
        if rejected is not None:
            rejected = rejected[:rows].cpu()
            if torch.any((rejected < 0) | (rejected > offsets.diff())):
                raise RuntimeError("310P DFlash rejected context length is outside the evaluated span")
            ends = ends - rejected
        live = token_indices < ends[row_indices]
        group_slots = []
        for group, table in zip(self._groups, self._host_tables(rows)):
            slots = draft_context_slots(
                host_positions,
                row_indices,
                live,
                table,
                page_size=group.page_size,
                page_count=group.page_count,
                null_pages=group.null_pages,
            )
            group_slots.append(slots.to(self.device))
        self._store_context(
            hidden_states,
            host_positions.to(self.device),
            [group_slots[index] for index in self._layer_group_indices],
        )

    def _run_merged_draft(self, num_input_tokens):
        invalid = self._prepare_full_draft(num_input_tokens) if self._capture_full_draft else None
        hidden = self.model(
            input_ids=self.input_ids[:num_input_tokens],
            positions=self.positions[:num_input_tokens],
            inputs_embeds=None,
        )
        if not self.device_handoff_enabled:
            return hidden
        # The input kernel uses from_anchor=False, so every live request samples
        # lanes 1..K. Keep this gather and the LM head in the backbone graph.
        rows = num_input_tokens // self.query_width
        sampled_hidden = hidden.reshape(rows, self.query_width, -1)[:, 1:].contiguous()
        if not self.use_dflash2_selector:
            tokens, _ = self.compute_draft_token_ids(sampled_hidden.flatten(0, 1), None)
            tokens = tokens.reshape(rows, self.num_speculative_tokens)
        else:
            candidates, unary = self.model.compute_candidates(sampled_hidden.flatten(0, 1))
            candidates = candidates.view(rows, self.num_speculative_tokens, self.selector_top_k)
            anchors = self.input_ids[:num_input_tokens].view(rows, self.query_width)[:, 0].contiguous()
            scores = self.model.model.candidate_selector.forward(
                candidates, unary.view_as(candidates), sampled_hidden, anchors,
            )
            tokens = greedy_selector_tokens(candidates, scores)
            if self.precision_audit is not None:
                self.precision_audit.candidates(hidden, candidates, unary, scores)
        return tokens if invalid is None else torch.where(invalid[:, None], INVALID_DRAFT_TOKEN, tokens)

    def _forward(self, rows, mode, descriptor=None, *, is_profile=False, device_prepare=False):
        metadata, rope_tables = (None, None)
        if self._groups:
            _, metadata, rope_tables = self._buffers(rows)
        with set_ascend_forward_context(
            metadata,
            self.vllm_config,
            num_tokens=rows * self.query_width,
            num_actual_tokens=rows * self.query_width,
            batch_descriptor=descriptor,
            aclgraph_runtime_mode=mode,
            is_draft_model=True,
            in_profile_run=is_profile,
            skip_compiled=True,
        ):
            self._rope.query_tables = None if device_prepare else rope_tables
            self._capture_full_draft = device_prepare
            try:
                return self._runnable(rows * self.query_width)
            finally:
                self._capture_full_draft = False
                self._rope.query_tables = None

    def _propose(
        self,
        num_speculative_tokens,
        target_token_ids,
        target_positions,
        target_hidden_states,
        next_token_ids,
        token_indices_to_sample,
        common_attn_metadata,
        target_model_batch_desc,
        sampling_metadata,
        num_rejected_tokens_gpu=None,
        context_only=False,
        **kwargs,
    ):
        self._last_draft_probs = None
        if self.store_context_on_skip and (context_only or num_speculative_tokens == 0):
            self._store_context_without_drafting(
                common_attn_metadata, target_positions, num_rejected_tokens_gpu, target_hidden_states
            )
            return torch.empty((common_attn_metadata.num_reqs, 0), dtype=torch.long, device=self.device)
        if num_speculative_tokens == 0:
            return torch.empty((common_attn_metadata.num_reqs, 0), dtype=torch.long, device=self.device)
        if num_speculative_tokens != self.num_speculative_tokens:
            raise ValueError(f"310P DFlash expects the configured K={self.num_speculative_tokens}")
        scheduler_output = kwargs.get("scheduler_output")
        if scheduler_output is not None and scheduler_output.scheduled_encoder_inputs:
            raise ValueError("310P DFlash L2 accepts text requests only")
        rows = common_attn_metadata.num_reqs
        count = target_token_ids.numel()
        self.runner._trace_dflash("draft_begin", rows=rows, context_tokens=count)
        descriptor = getattr(self.runner, "_dflash_target_graph", None)
        mode = CUDAGraphMode.FULL if descriptor is not None else CUDAGraphMode.NONE
        if mode == CUDAGraphMode.FULL and (
            descriptor != target_model_batch_desc
            or descriptor.num_tokens != rows * self.query_width
            or not isinstance(self._runnable, ACLGraphWrapper)
            or descriptor not in self._runnable.concrete_aclgraph_entries
        ):
            raise RuntimeError(f"Missing matching 310P DFlash draft graph for {descriptor}")
        full_draft = mode == CUDAGraphMode.FULL and self.device_handoff_enabled
        sampled_gpu = kwargs.get("sampled_token_ids_gpu")
        if full_draft and sampled_gpu is None:
            raise RuntimeError("310P DFlash full draft graph requires uniform padded sampled token IDs")
        prepared = None
        if sampled_gpu is not None:
            if count != rows * self.query_width:
                raise RuntimeError("310P DFlash device preparation expects uniform target decode")
            inputs = self._full_inputs(rows)
            positions = target_positions[0] if target_positions.ndim == 2 else target_positions
            inputs.positions[:count].copy_(positions)
            self._stage_full_hidden_states(inputs.hidden, target_hidden_states, count)
            inputs.sampled.copy_(sampled_gpu)
            if inputs.table_counts is not None:
                self._stage_target_block_tables(inputs, rows)
            else:
                self._upload_full_tables(inputs, self._host_tables(rows))
            self.runner._trace_dflash("draft_device_prepare", mode=mode.name)
        else:
            tables = self._host_tables(rows)
            if self.use_cuda_graph:
                self.runner._trace_dflash("draft_prior_stream_wait_begin")
                torch.npu.current_stream().synchronize()
                self.runner._trace_dflash("draft_prior_stream_wait_end")
            prepared = self._prepare(
                common_attn_metadata, target_positions, next_token_ids, num_rejected_tokens_gpu, tables
            )
            context_positions = self._context_out[0, 0, :count]
            context_slots = [self._context_out[index, 1, :count] for index in self._layer_group_indices]
            self.runner._trace_dflash("draft_context_kv_begin")
            self._store_context(target_hidden_states, context_positions, context_slots)
            self.runner._trace_dflash("draft_context_kv_enqueued")
            self.runner._trace_dflash("draft_stage_begin")
            self._stage(prepared, tables)
            self.runner._trace_dflash("draft_stage_enqueued")
        self.runner._trace_dflash("draft_forward_begin", mode=mode.name, tokens=rows * self.query_width)
        hidden = self._forward(rows, mode, descriptor, device_prepare=sampled_gpu is not None)
        self.runner._trace_dflash("draft_forward_enqueued")
        if self.precision_audit is not None:
            # The target and draft graphs can reuse graph-pool storage. Audit
            # the staged features consumed by the FC, not the old target views.
            audit_hidden = inputs.hidden if sampled_gpu is not None else target_hidden_states
            self.precision_audit.proposal(
                self, mode.name, audit_hidden, target_positions, hidden, sampled_gpu is not None
            )
        if mode == CUDAGraphMode.FULL and rows not in self._draft_route_logged:
            self._draft_route_logged.add(rows)
            logger.info(
                "310P DFlash graph replay component=draft rank=%d tokens=%d full_draft=%s",
                get_tensor_model_parallel_rank(),
                rows * self.query_width,
                full_draft,
            )
        if self.device_handoff_enabled:
            if mode == CUDAGraphMode.FULL and self.use_dflash2_selector and rows not in self._selector_route_logged:
                self._selector_route_logged.add(rows)
                logger.info(
                    "310P DFlash2 graph replay component=selector rank=%d tokens=%d selector_rows=%d selector_top_k=%d",
                    get_tensor_model_parallel_rank(),
                    rows * self.query_width,
                    rows * self.num_speculative_tokens,
                    self.selector_top_k,
                )
            return hidden
        assert prepared is not None
        indices = pack_query_lanes(prepared[0, :, 3], self.num_speculative_tokens).to(self.device)
        self.runner._trace_dflash("draft_sample_begin")
        draft_ids, _ = self.compute_draft_token_ids(hidden.index_select(0, indices), None)
        self.runner._trace_dflash("draft_sample_end")
        return draft_ids.view(rows, self.num_speculative_tokens)

    def dummy_run(
        self,
        num_tokens,
        num_reqs=0,
        num_tokens_across_dp=None,
        aclgraph_runtime_mode=CUDAGraphMode.NONE,
        batch_descriptor=None,
        dummy_compute_logits=lambda hidden_states: None,
        is_profile=False,
        **kwargs,
    ):
        rows = min(max(num_reqs, 1), self.max_batch_size)
        if self._groups:
            prepared = torch.zeros((len(self._groups), rows, QUERY_FIELDS, DFLASH_QUERY_DMA_LANES), dtype=torch.int32)
            query_lanes = torch.arange(self.query_width, dtype=torch.int32)
            prepared[:, :, 1, : self.query_width] = query_lanes
            prepared[:, :, REQUEST_INFO, 2] = self.query_width
            tables = []
            for index, group in enumerate(self._groups):
                first_pages = torch.arange(group.null_pages, group.null_pages + rows, dtype=torch.int32)
                if group.page_count < group.null_pages + rows or group.page_size < self.query_width + int(
                    self.device_handoff_enabled
                ):
                    raise ValueError("310P DFlash graph dummy rows do not fit in allocated draft cache")
                table = torch.zeros((rows, group.table_width), dtype=torch.int32)
                table[:, 0] = first_pages
                tables.append(table)
                prepared[index, :, 2, : self.query_width] = first_pages[:, None] * group.page_size + query_lanes
            self._stage(prepared, tables)
        elif is_profile:
            count = min(num_tokens, self.max_num_tokens)
            with set_ascend_forward_context(
                None, self.vllm_config, num_tokens=count, is_draft_model=True, skip_compiled=True
            ):
                self.model.precompute_and_store_context_kv(
                    self._dflash_hidden_states[:count],
                    self._context_positions_buffer[:count],
                )
        full_draft = self.device_handoff_enabled and aclgraph_runtime_mode == CUDAGraphMode.FULL
        if full_draft:
            inputs = self._full_inputs(rows)
            inputs.positions[:rows * self.query_width].copy_(query_lanes.repeat(rows))
            inputs.sampled.fill_(-1)
            inputs.sampled[:, 0].zero_()
            # The accepted context lane occupies slot zero within each page.
            # Query positions start at one and remain inside the same page.
            if inputs.table_counts is not None:
                for dest, table in zip(inputs.raw_tables, tables):
                    dest.copy_(table)
                inputs.table_counts.fill_(1)
            else:
                self._upload_full_tables(inputs, tables)
        hidden_states = self._forward(
            rows, aclgraph_runtime_mode, batch_descriptor, is_profile=is_profile, device_prepare=full_draft
        )
        if not self.device_handoff_enabled:
            dummy_compute_logits(hidden_states)
        if aclgraph_runtime_mode == CUDAGraphMode.FULL:
            logger.info(
                "310P DFlash graph ready component=draft rank=%d tokens=%d",
                get_tensor_model_parallel_rank(),
                rows * self.query_width,
            )
