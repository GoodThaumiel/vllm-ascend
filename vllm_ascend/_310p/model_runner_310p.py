#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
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
# This file is a part of the vllm-ascend project.
#

from __future__ import annotations

import math
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass
from functools import partial
from time import perf_counter_ns, time_ns
from typing import Any, cast

import numpy as np
import torch
import torch.nn as nn
import torch_npu
from vllm import envs
from vllm.config import CUDAGraphMode
from vllm.distributed import get_tensor_model_parallel_rank, tensor_model_parallel_all_gather
from vllm.forward_context import get_forward_context
from vllm.logger import logger
from vllm.model_executor.layers.mamba.mamba_utils import get_temporal_copy_spec
from vllm.sequence import IntermediateTensors
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import get_dtype_size
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    EncoderOnlyAttentionSpec,
    KVCacheConfig,
    KVCacheSpec,
    MambaSpec,
    UniformTypeKVCacheSpecs,
)
from vllm.v1.outputs import DraftTokenIds, SamplerOutput
from vllm.v1.spec_decode.metadata import SpecDecodeMetadata

from vllm_ascend import envs as ascend_envs
from vllm_ascend._310p.block_table import MultiGroupBlockTable as MultiGroupBlockTable310
from vllm_ascend._310p.dflash_config import dflash_prefix_align_enabled
from vllm_ascend._310p.dflash_handoff import uniform_greedy_verify, vocab_parallel_greedy_ids
from vllm_ascend._310p.dflash_kv_layout import dflash_blocks_per_request, dflash_shared_kv_layout
from vllm_ascend._310p.kv_block_zeroer import AscendKVBlockZeroer310
from vllm_ascend._310p.kv_cache_sharing import get_310p_dflash_private_page_bytes, get_310p_shared_cache_slots
from vllm_ascend._310p.npu_input_batch import NPUInputBatch310 as NPUInputBatch
from vllm_ascend._310p.operator_libraries import load_operator_library
from vllm_ascend._310p.ops.prefill_gmm import supports_device
from vllm_ascend._310p.ops.replayssm_sd import (
    COMPACT_TILE_V,
    CORES,
    VERIFY_TILE_V,
    load_replayssm_sd_310p_ops,
    replayssm_sd_310p_dispatch,
)
from vllm_ascend._310p.ops.replayssm_sd_trace import ReplaySSM310Trace
from vllm_ascend._310p.ops.rgdr_grouped import grouped_rgdr_launch_config
from vllm_ascend._310p.ops.rotary_embedding import prepare_mrope_cos_sin_slices_from_runner
from vllm_ascend._310p.qwen4_config import QWEN4_ARCHITECTURES
from vllm_ascend._310p.sample.rejection_sampler import AscendRejectionSampler310
from vllm_ascend._310p.sample.sampler import AscendSampler310
from vllm_ascend.attention.attention_v1 import AscendAttentionState
from vllm_ascend.compilation.acl_graph import ACLGraphWrapper
from vllm_ascend.distributed.utils import get_decode_context_model_parallel_world_size
from vllm_ascend.ops.replayssm.cache import replayssm_sd_enabled
from vllm_ascend.ops.vocab_parallel_embedding import AscendLogitsProcessor, AscendParallelLMHead, VocabParallelMode
from vllm_ascend.spec_decode.utils import (
    update_num_computed_tokens_for_batch_change,
)
from vllm_ascend.utils import (
    ACL_FORMAT_FRACTAL_NZ,
    get_kv_cache_tensor_layers,
    is_rc_device,
    lmhead_tp_enable,
)
from vllm_ascend.worker.model_runner_v1 import NPUModelRunner

_NGRAM_GRAPH_UNIFORM_DECODE_QUERY_LEN = 1
_ATTENTION_BLOCK_SIZE_LIMIT = 128 * 128
_DEVICE_DRAFT_PLACEHOLDER = -3
_FP32_EXACT_INTEGER_LIMIT = 1 << 24


@dataclass
class _ResidentDraftBatch:
    token_ids: torch.Tensor
    req_ids: list[str]
    host_ids: list[list[int]] | None = None



def _replay_checkpoint_copy_spec(state, block_ids, block_index, _accepted):
    # The accepted ordinal selects a convolution slice. The SSM checkpoint
    # stays in the first slot, with newer recurrent updates in the ring.
    return get_temporal_copy_spec(state, block_ids, block_index, 1)


class NPUModelRunner310(NPUModelRunner):
    """
    310P model runner with a distinct ACL graph capture/replay contract from 910B:

    - Capture: ACLGraphWrapper records the full forward inside ``torch.npu.graph``.
      310P attention calls NPU ops directly (paged / splitfuse), without mainline
      ``full_graph_fia`` / ``full_graph_pa`` graph_task registration.
    - Replay: refresh shared runner buffers (block_table, seq_lens, query_start_loc,
      slot_mapping via CPU prepare + copy_to_gpu) so tensor addresses stay stable,
      then ``aclgraph.replay()``.
    """

    # Inherited from parent runner; annotated here to satisfy strict type checks.
    # 310P Attention requires private ACL NZ K/V buffers while Mamba uses
    # separate contiguous state buffers, so it cannot overlay both cache groups
    # on vLLM #51718's standardized shared backing allocation.
    supports_standardized_shared_kv_backing = False
    uniform_decode_query_len: int
    _spec_dummy_capture: bool = False
    _keep_dflash_drafts_on_device: bool = False
    _dflash_mixed_device_draft_ids: bool = False
    _dflash_mixed_tile_map = None
    _dflash_timing_trace: bool = False
    _dflash_handoff_mstx: bool = False
    _dflash_prepare_target_inputs: bool = False
    _dflash_target_text_mrope: bool = False
    _defer_inline_draft_validation: bool = False
    _dflash_drafts_to_validate: _ResidentDraftBatch | None = None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._dflash_trace_limit = (
            ascend_envs.VLLM_ASCEND_310P_DFLASH_STAGE_TRACE
            if self.speculative_config is not None and self.speculative_config.method == "dflash"
            else 0
        )
        self._dflash_trace_step = 0
        self._dflash_handoff_mstx = bool(self._dflash_trace_limit and ascend_envs.VLLM_ASCEND_310P_DFLASH_HANDOFF_MSTX)
        if self._dflash_handoff_mstx:
            from vllm_ascend._310p.dflash_handoff_profile import install_worker_trace

            install_worker_trace(type(self))
        self._dflash_timing_trace = bool(
            (self.vllm_config.additional_config or {}).get("dflash_timing_trace", False)
        )
        self._dflash_reported_replays: set[int] = set()
        self._dflash_target_handoff = bool(
            (self.vllm_config.additional_config or {}).get("dflash_target_handoff", False)
        )
        self._dflash_greedy_lanes: torch.Tensor | None = None
        self._dflash_spec_indices: tuple[torch.Tensor, ...] | None = None
        self._accepted_tokens_ready_on_host = False
        self._dflash_draft_scatter: torch.Tensor | None = None
        self._keep_dflash_drafts_on_device = bool(
            (self.vllm_config.additional_config or {}).get("dflash_device_draft_ids", False)
        )
        self._defer_inline_draft_validation = (
            self._keep_dflash_drafts_on_device
            and (self.vllm_config.additional_config or {}).get("dflash_inline_draft_slots", False)
            and self.vllm_config.kv_transfer_config is None
        )
        self._dflash_mixed_device_draft_ids = (
            self._defer_inline_draft_validation
            and (self.vllm_config.additional_config or {}).get("dflash_mixed_device_draft_ids", False)
        )
        self._dflash_prepare_target_inputs = self._dflash_target_handoff and bool(
            (self.vllm_config.additional_config or {}).get("dflash_prepare_target_inputs", False)
        )
        self._dflash_target_headers = None
        self._uniform_dflash_sample = False
        self._drafts_pending_readback: _ResidentDraftBatch | None = None
        self._resident_dflash_drafts: dict[str, tuple[_ResidentDraftBatch, int]] = {}
        self._consumed_dflash_drafts: dict[str, tuple[_ResidentDraftBatch, int, int]] = {}
        spec = self.speculative_config
        grouped_library = None
        if (
            spec is not None
            and spec.method in ("mtp", "dflash")
            and 1 <= self.num_spec_tokens <= 7
            and self.parallel_config.tensor_parallel_size == 2
            and self._replayssm_sd_ring_slots is None
            and not self.cache_config.use_replayssm
            and not ascend_envs.VLLM_ASCEND_REPLAYSSM_310_TRACE_CONFIG
            and (self.cache_config.mamba_cache_mode == "none" or dflash_prefix_align_enabled(spec, self.cache_config))
            and supports_device(self.device)
        ):
            grouped_library = load_operator_library("librgdr_v310_cube_fp16_torch.so", "rgdr_v310_cube_fp16", "run_")
        if grouped_library is not None:
            cores, probe = grouped_rgdr_launch_config()
            method = self.speculative_config.method
            if method == "dflash" and probe is None:
                raise RuntimeError("Rebuild the 310P grouped RGDR library with rank1-gather16-interleave for DFlash")
            logger.info(
                "310P grouped FP16 RGDR enabled rank=%d method=%s K=%d variant=%s cores=%d library=%s",
                get_tensor_model_parallel_rank(),
                method,
                self.num_spec_tokens,
                "rank1-gather16-interleave" if probe is not None else "legacy-grouped",
                cores,
                grouped_library,
            )
        if self._replayssm_sd_ring_slots is not None:
            load_replayssm_sd_310p_ops()
            if self.cache_config.mamba_cache_mode == "align":
                logger.info("310P ReplaySSM SD align enabled for prefill prefix caching")
            width, verify, compact = replayssm_sd_310p_dispatch(self.speculative_config)
            logger.info(
                "310P ReplaySSM SD dispatch rank=%d method=%s logical_width=%d physical_width=%d "
                "verify=%d/tile%d compact=%d/tile%d cores=%d",
                get_tensor_model_parallel_rank(),
                self.speculative_config.method,
                self.num_spec_tokens + 1,
                width,
                verify,
                VERIFY_TILE_V,
                compact,
                COMPACT_TILE_V,
                CORES,
            )
        self._replayssm_trace = None
        trace_config = ascend_envs.VLLM_ASCEND_REPLAYSSM_310_TRACE_CONFIG
        if trace_config:
            if (
                not self.model_config.enforce_eager
                or self.use_async_scheduling
                or self.speculative_config is None
                or self.speculative_config.method != "mtp"
                or self.speculative_config.num_speculative_tokens != 3
                or self.parallel_config.tensor_parallel_size != 2
                or self.parallel_config.pipeline_parallel_size != 1
                or self.parallel_config.data_parallel_size != 1
            ):
                raise ValueError("Replay trace requires eager, synchronous MTP3, TP2, PP1 and DP1")
            self._replayssm_trace = ReplaySSM310Trace(trace_config, get_tensor_model_parallel_rank())
        self.input_batch = NPUInputBatch(
            max_num_reqs=self.max_num_reqs,
            max_model_len=max(self.model_config.max_model_len, self.max_encoder_len),
            max_num_batched_tokens=self.max_num_tokens,
            device=self.device,
            pin_memory=self.pin_memory,
            vocab_size=self.model_config.get_vocab_size(),
            block_sizes=[self.block_size],
            kernel_block_sizes=[[self.cache_config.block_size]],
            is_spec_decode=bool(self.vllm_config.speculative_config),
            logitsprocs=self.input_batch.logitsprocs,
            is_pooling_model=self.is_pooling_model,
            num_speculative_tokens=(
                self.vllm_config.speculative_config.num_speculative_tokens if self.vllm_config.speculative_config else 0
            ),
            cp_kv_cache_interleave_size=self.parallel_config.cp_kv_cache_interleave_size,
            use_replayssm=self.cache_config.use_replayssm or replayssm_sd_enabled(self.vllm_config),
        )
        self._acl_format = ACL_FORMAT_FRACTAL_NZ
        logger.info_once("Weight layout uses FRACTAL_NZ.")
        self.sampler = AscendSampler310()
        if getattr(self, "rejection_sampler", None) is not None:
            self.rejection_sampler = AscendRejectionSampler310(self.sampler)
        if self.speculative_config is not None and self.speculative_config.method == "ngram":
            # 310P ngram requires decode-only graph shapes to be built with q_len=1.
            # Keep dispatcher's internal query_len in sync to avoid key-init assert.
            self.cudagraph_dispatcher.uniform_decode_query_len = _NGRAM_GRAPH_UNIFORM_DECODE_QUERY_LEN
            logger.info_once("Ngram speculative decoding uses uniform_decode_query_len=1 for graph capture.")

        self._q4_dummy = False
        self._q4_uniform_dummy = False
        self._q4_decode = None
        self._q4_prefix = None
        self._q4_slots = None
        self._q4_step = None
        if self.model_config.architecture in QWEN4_ARCHITECTURES:
            from vllm_ascend._310p.ops.qwen4_state import RequestSlots

            if self.speculative_config is not None and self.speculative_config.method == "mtp":
                # 0.30 allocates a single H vector except for DeepSeek V4.
                # Qwen4 feeds the four uncollapsed HC streams to every MTP step.
                text = self.model_config.hf_text_config
                width = text.hidden_size * text.hc_count
                if self.drafter.hidden_size != width:
                    self.drafter.hidden_size = width
                    self.drafter.hidden_states = self.drafter.hidden_states.new_zeros(
                        (self.drafter.max_num_tokens, width)
                    )
            self._q4_slots = RequestSlots(
                self.scheduler_config.max_num_seqs, self.model_config.hf_text_config.eos_token_id
            )

    def _update_states(self, scheduler_output: SchedulerOutput):
        if self._q4_slots is not None:
            self._q4_slots.release(
                scheduler_output.finished_req_ids
                | (scheduler_output.preempted_req_ids or set())
                | scheduler_output.scheduled_cached_reqs.resumed_req_ids
            )
        if self._keep_dflash_drafts_on_device:
            for req_id in (
                scheduler_output.finished_req_ids
                | (scheduler_output.preempted_req_ids or set())
                | scheduler_output.scheduled_cached_reqs.resumed_req_ids
            ):
                self._resident_dflash_drafts.pop(req_id, None)
        deferred = super()._update_states(scheduler_output)
        if scheduler_output.finished_req_ids:
            # condense() rewrites block_table.np (move_row). Drain the previous
            # step's ACL graph replay on the NPU stream before the condensed
            # CPU layout is uploaded and read as attn_metadata.block_tables.
            # Main-line Ascend relies on the end-of-_prepare_inputs Triton
            # slot-mapping kernel (reads block_table.gpu) for stream ordering;
            # 310P uses CPU NumPy for slot_mapping and needs this barrier on
            # layout-change steps only.
            self._trace_dflash("target_layout_change_wait_begin")
            torch.npu.current_stream().synchronize()
            self._trace_dflash("target_layout_change_wait_end")
        return deferred

    @contextmanager
    def temporary_modify_uniform_decode_query_len(self):
        # This is only needed for the 310P ngram path where dispatcher uses q_len=1
        # while runner's default uniform_decode_query_len remains 1 + num_spec_tokens.
        # TODO: remove this temporary override after upstream supports independent
        # decode capture query_len for backend-specific paths.
        if self.speculative_config is None or self.speculative_config.method != "ngram":
            yield
            return

        original_uniform_decode_query_len = self.uniform_decode_query_len
        self.uniform_decode_query_len = _NGRAM_GRAPH_UNIFORM_DECODE_QUERY_LEN
        try:
            yield
        finally:
            self.uniform_decode_query_len = original_uniform_decode_query_len

    def _determine_batch_execution_and_padding(
        self,
        num_tokens: int,
        num_reqs: int,
        num_scheduled_tokens_np: np.ndarray,
        max_num_scheduled_tokens: int,
        use_cascade_attn: bool,
        allow_microbatching: bool = False,
        force_eager: bool = False,
        force_uniform_decode: bool | None = None,
        force_has_lora: bool | None = None,
        force_num_active_loras: int | None = None,
        num_encoder_reqs: int = 0,
    ):
        is_prefilling = (
            self.input_batch.num_computed_tokens_cpu[:num_reqs] < self.input_batch.num_prompt_tokens[:num_reqs]
        )
        if (
            self.speculative_config is not None
            and self._replayssm_sd_ring_slots is not None
            and not force_uniform_decode
        ):
            is_prefilling |= (
                self.input_batch.num_computed_tokens_cpu[:num_reqs] < self.input_batch.replayssm_decode_base[:num_reqs]
            )
            # The pilot captures only full-width batches with an exact graph
            # shape. Padded/mixed batches use the variable-width eager path.
            if np.any(is_prefilling) or num_tokens not in self.cudagraph_batch_sizes:
                force_eager = True
        is_all_decode = not np.any(is_prefilling)
        if self._q4_slots is not None and not self._q4_uniform_dummy:
            # A one-token final prompt chunk is not a decode. Its PLE
            # history may still need clearing after slot reuse.
            width = 1 + self.num_spec_tokens
            force_eager |= not is_all_decode or max_num_scheduled_tokens != width or num_tokens != num_reqs * width
            if self.num_spec_tokens:
                force_eager |= num_tokens not in self.cudagraph_batch_sizes
        is_dflash = self.speculative_config is not None and self.speculative_config.method == "dflash"
        if is_dflash and not self._spec_dummy_capture:
            # Uncaptured batches must not be padded to another descriptor:
            # the draft graph owns exact-size KV and query buffers.
            force_eager |= not is_all_decode or num_tokens not in self.cudagraph_batch_sizes

        # Capture dispatch runs before the dummy attention metadata is built.
        attn_state = AscendAttentionState.SpecDecoding if self._spec_dummy_capture else self.attn_state
        if attn_state in (AscendAttentionState.ChunkedPrefill, AscendAttentionState.PrefillCacheHit):
            force_eager = True

        # Spec decoding graph replay is only valid for uniform spec-decode batches (q_len = 1 + K).
        if self.speculative_config is not None and (
            attn_state != AscendAttentionState.SpecDecoding
            or max_num_scheduled_tokens != self.uniform_decode_query_len
            or num_tokens != max_num_scheduled_tokens * num_reqs
        ):
            force_eager = True

        if force_uniform_decode is None and self.attn_state == AscendAttentionState.DecodeOnly:
            decode_query_len = _NGRAM_GRAPH_UNIFORM_DECODE_QUERY_LEN
            if (
                max_num_scheduled_tokens == decode_query_len
                and num_tokens == max_num_scheduled_tokens * num_reqs
                and is_all_decode
            ):
                # Respect explicit caller override: only force when unset.
                force_uniform_decode = True

        result = super()._determine_batch_execution_and_padding(
            num_tokens=num_tokens,
            num_reqs=num_reqs,
            num_scheduled_tokens_np=num_scheduled_tokens_np,
            max_num_scheduled_tokens=max_num_scheduled_tokens,
            use_cascade_attn=use_cascade_attn,
            allow_microbatching=allow_microbatching,
            force_eager=force_eager,
            force_uniform_decode=force_uniform_decode,
            force_has_lora=force_has_lora,
            force_num_active_loras=force_num_active_loras,
            num_encoder_reqs=num_encoder_reqs,
        )
        if (
            is_dflash
            and not force_eager
            and is_all_decode
            and self.compilation_config.cudagraph_mode == CUDAGraphMode.FULL_DECODE_ONLY
            and not self._spec_dummy_capture
            and (result[0] != CUDAGraphMode.FULL or result[1].num_tokens != num_tokens)
        ):
            raise RuntimeError(f"310P DFlash uniform decode missed its exact target graph: {result[:2]}")
        return result

    def _build_attention_metadata(self, *args: Any, **kwargs: Any):
        # Parent dummy_run assigns ChunkedPrefill for non-MLA MTP (910B FIA graph).
        # 310P must capture SpecDecoding + splitfuse for SpecDecoding uniform decode graphs.
        # TODO: Migrate 310P MTP graph capture and replay before dropping SpecDecoding.
        if self._spec_dummy_capture:
            self.attn_state = AscendAttentionState.SpecDecoding
        return super()._build_attention_metadata(*args, **kwargs)

    def _pad_query_start_loc_for_fia(
        self,
        query_start_loc: torch.Tensor,
        num_tokens_padded: int,
        num_reqs_padded: int,
        num_reqs: int,
        cudagraph_runtime_mode: CUDAGraphMode | None = None,
        batch_desc_num_reqs: int | None = None,
    ) -> int:
        # Keep this aligned with the dispatcher because batch_desc.num_reqs is
        # generated by dispatcher._create_padded_batch_descriptor().
        # For 310P ngram we intentionally set dispatcher q_len=1, while runner's
        # default uniform_decode_query_len may remain 1 + num_spec_tokens.
        uniform_decode_query_len = self.cudagraph_dispatcher.uniform_decode_query_len

        if num_tokens_padded == num_reqs_padded * uniform_decode_query_len:
            # Uniform-batch case: num_reqs must be no greater than num_reqs_padded
            assert num_reqs <= num_reqs_padded

            last_loc = query_start_loc.np[num_reqs]
            query_start_loc.np[num_reqs + 1 : num_reqs_padded + 1] = (
                self.arange_np[1 : num_reqs_padded + 1 - num_reqs] * uniform_decode_query_len + last_loc
            )
        else:
            # Mixed-batch case: num_reqs must equal num_reqs_padded
            assert num_reqs == num_reqs_padded

            # Insert a dummy request instead of setting query_start_loc[num_reqs] = num_tokens_padded directly
            query_start_loc.np[num_reqs_padded + 1] = num_tokens_padded
            num_reqs_padded = num_reqs_padded + 1

        query_start_loc.copy_to_gpu()
        return num_reqs_padded

    def _get_ascend_mamba_state_copy_funcs(self):
        copy_funcs = super()._get_ascend_mamba_state_copy_funcs()
        if self._replayssm_sd_ring_slots is None or self.cache_config.mamba_cache_mode != "align":
            return copy_funcs
        return {
            mamba_type: (funcs[0], _replay_checkpoint_copy_spec) if len(funcs) == 2 else funcs
            for mamba_type, funcs in copy_funcs.items()
        }

    def _wait_num_accepted_tokens(self) -> None:
        if not self._accepted_tokens_ready_on_host:
            super()._wait_num_accepted_tokens()

    def _publish_accepted_tokens_from_host(self, sampled_token_ids_cpu: torch.Tensor) -> bool:
        if (
            not self._dflash_target_handoff
            or self.use_async_scheduling
            or self._replayssm_sd_ring_slots is None
            or self.cache_config.mamba_cache_mode != "align"
        ):
            return False
        # Bookkeeping has already waited for these padded results on the copy stream.
        # Keep the exact accepted-count contract of the device postprocess.
        rows = sampled_token_ids_cpu.size(0)
        self.input_batch.num_accepted_tokens_cpu[:rows] = np.count_nonzero(
            sampled_token_ids_cpu.numpy() != -1, axis=1
        )
        self._accepted_tokens_ready_on_host = True
        return True

    def _update_states_after_model_execute(
        self, output_token_ids: torch.Tensor, scheduler_output: SchedulerOutput
    ) -> None:
        self._accepted_tokens_ready_on_host = False
        if self._replayssm_sd_ring_slots is None or self.cache_config.mamba_cache_mode != "align":
            return super()._update_states_after_model_execute(output_token_ids, scheduler_output)

        # Decode slots stay private. Native align postprocessing would try
        # to publish a candidate SSM slot, which does not exist in Replay.
        num_reqs = output_token_ids.size(0)
        accepted = self.num_accepted_tokens.gpu[:num_reqs]
        accepted.copy_((output_token_ids != -1).sum(dim=1))
        self.input_batch.num_accepted_tokens_cpu_tensor[:num_reqs].copy_(accepted, non_blocking=True)
        assert self.num_accepted_tokens_event is not None
        self.num_accepted_tokens_event.record()

    def _build_attn_state(self, num_reqs, num_scheduled_tokens, num_valid_tokens):
        attn_state = super()._build_attn_state(num_reqs, num_scheduled_tokens, num_valid_tokens)
        if (
            self.speculative_config is not None
            and not np.all(self.input_batch.num_computed_tokens_cpu[:num_reqs] == 0)
            and np.all(num_scheduled_tokens == self.uniform_decode_query_len)
        ):
            # TODO: Retire this state with the 310P MTP splitfuse graph path.
            attn_state = AscendAttentionState.SpecDecoding
            self.attn_state = attn_state
        return attn_state

    def _calc_spec_decode_metadata(
        self,
        num_draft_tokens: np.ndarray,
        cu_num_scheduled_tokens: np.ndarray,
        resident_drafts: torch.Tensor | None = None,
    ) -> SpecDecodeMetadata:
        rows = len(num_draft_tokens)
        k = self.num_spec_tokens
        width = k + 1
        if (
            not self._dflash_target_handoff
            or self.speculative_config is None
            or self.speculative_config.method != "dflash"
            or self.use_async_scheduling
            or not rows
            or cu_num_scheduled_tokens[-1] != rows * width
            or not np.all(num_draft_tokens == k)
        ):
            return super()._calc_spec_decode_metadata(num_draft_tokens, cu_num_scheduled_tokens)

        # Every scheduled row supplies k drafts plus one verified token.
        # With exactly rows * (k + 1) scheduled tokens, these indices depend
        # only on the batch size and configured width.
        if self._dflash_spec_indices is None:
            row_ends = torch.arange(1, self.max_num_reqs + 1, dtype=torch.int32, device=self.device)
            packed = torch.arange(
                self.max_num_reqs * width, dtype=torch.int32, device=self.device
            ).reshape(-1, width)
            self._dflash_spec_indices = (
                row_ends * k,
                row_ends * width,
                packed[:, :-1].contiguous().flatten(),
                packed[:, -1].contiguous(),
                packed.flatten(),
            )
        cu_draft, cu_sampled, target, bonus, logits = self._dflash_spec_indices
        if resident_drafts is None:
            draft = self.input_ids.gpu[: rows * width].reshape(rows, width)[:, 1:].contiguous().flatten()
        else:
            # The device preparation already packed these same sanitized draft IDs.
            draft = resident_drafts.view(-1)
        return SpecDecodeMetadata(
            draft_token_ids=draft,
            num_draft_tokens=[k] * rows,
            cu_num_draft_tokens=cu_draft[:rows],
            cu_num_sampled_tokens=cu_sampled[:rows],
            target_logits_indices=target[: rows * k],
            bonus_logits_indices=bonus[:rows],
            logits_indices=logits[: rows * width],
        )

    def _prepare_inputs(  # type: ignore[override]
        self,
        scheduler_output: SchedulerOutput,
        num_scheduled_tokens: np.ndarray,
    ) -> tuple[torch.Tensor, SpecDecodeMetadata | None, int]:
        """
        310P cannot use the Triton slot-mapping kernel or the generic NPU Add
        kernels used by the base runner for decode metadata. Keep those pieces
        on CPU and upload the prepared tensors.
        """
        total_num_scheduled_tokens = scheduler_output.total_num_scheduled_tokens
        assert total_num_scheduled_tokens > 0
        num_reqs = self.input_batch.num_reqs
        assert num_reqs > 0
        if self._dflash_trace_limit:
            self._dflash_trace_step += 1
            if self._dflash_trace_step <= self._dflash_trace_limit:
                drafts = scheduler_output.scheduled_spec_decode_tokens
                remaining_prompt = np.maximum(
                    self.input_batch.num_prompt_tokens[:num_reqs] - self.input_batch.num_computed_tokens_cpu[:num_reqs],
                    0,
                )
                self._trace_dflash(
                    "target_input_begin",
                    rows=num_reqs,
                    tokens=total_num_scheduled_tokens,
                    max_query=int(num_scheduled_tokens.max()),
                    spec_rows=len(drafts),
                    query_lens=num_scheduled_tokens.tolist(),
                    remaining_prompt_lens=remaining_prompt.tolist(),
                    draft_lens=[len(drafts.get(req_id, ())) for req_id in self.input_batch.req_ids[:num_reqs]],
                    preempted=sorted(scheduler_output.preempted_req_ids or ()),
                    resumed=sorted(scheduler_output.scheduled_cached_reqs.resumed_req_ids),
                )

        block_table = cast(MultiGroupBlockTable310, self.input_batch.block_table)
        if not self._dflash_prepare_target_inputs:
            block_table.commit_block_table(num_reqs)

        req_indices = np.repeat(self.arange_np[:num_reqs], num_scheduled_tokens)

        if not scheduler_output.scheduled_spec_decode_tokens:
            num_valid_tokens = num_scheduled_tokens
        else:
            num_valid_tokens = np.array(
                [
                    scheduler_output.num_scheduled_tokens[i]
                    - len(scheduler_output.scheduled_spec_decode_tokens.get(i, []))
                    for i in self.input_batch.req_ids
                ],
                dtype=np.int32,
            )
        attn_state = self._build_attn_state(num_reqs, num_scheduled_tokens, num_valid_tokens)

        resident_target = self._select_resident_target_inputs(scheduler_output, num_scheduled_tokens, block_table)
        if self._dflash_prepare_target_inputs:
            if resident_target is None:
                block_table.commit_block_table(num_reqs)
            else:
                uploads = block_table.commit_resident_rows(num_reqs)
                self._trace_dflash("target_resident_page_tables", uploads=uploads, groups=len(block_table.block_tables))

        with_prefill = attn_state not in [AscendAttentionState.DecodeOnly, AscendAttentionState.SpecDecoding]
        self.with_prefill = with_prefill

        cu_num_tokens = self._get_cumsum_and_arange(num_scheduled_tokens, self.query_pos.np)
        prev_req_id_to_index = self.input_batch.prev_req_id_to_index
        self._compute_prev_positions(num_reqs)

        if self.num_accepted_tokens_event is not None:
            self._wait_num_accepted_tokens()
            # Keep accepted-token ownership by request when async scheduling
            # condenses/reorders the 310P input batch.
            self._sync_num_accepted_tokens(num_reqs, has_prev_mapping=bool(prev_req_id_to_index))
            self.num_accepted_tokens.np[num_reqs:].fill(1)
            self.num_accepted_tokens.copy_to_gpu()
        else:
            if is_rc_device():
                self.num_accepted_tokens.np[num_reqs:].fill(1)
                self.num_accepted_tokens.copy_to_gpu()
            else:
                self.num_accepted_tokens.np.fill(1)
                self.num_accepted_tokens.gpu.fill_(1)

        self._restore_replayssm_sd_deferred_state()

        need_async_num_computed_update = (
            self.use_async_spec_decode and self.valid_sampled_token_count_gpu is not None and prev_req_id_to_index
        )

        if need_async_num_computed_update:
            self.prev_positions.copy_to_gpu(num_reqs)
            self.prev_num_draft_tokens.copy_to_gpu()
            cpu_values = self.input_batch.num_computed_tokens_cpu_tensor[:num_reqs].to(
                device=self.device, non_blocking=True
            )
            update_num_computed_tokens_for_batch_change(
                self.num_computed_tokens,
                self.num_accepted_tokens.gpu[:num_reqs],
                self.prev_positions.gpu[:num_reqs],
                self.valid_sampled_token_count_gpu,
                self.prev_num_draft_tokens.gpu,
                cpu_values,
            )
            # Make sure D2H is synchronized.
            self.input_batch.num_computed_tokens_cpu_tensor[:num_reqs].copy_(
                self.num_computed_tokens[:num_reqs], non_blocking=False
            )
        else:
            self.num_computed_tokens[:num_reqs].copy_(
                self.input_batch.num_computed_tokens_cpu_tensor[:num_reqs],
                non_blocking=True,
            )
        # Make sure when you update the positions and slot mapping, num_computed_tokens_cpu
        # has been corrected.
        positions_np = self._positions_np_buf[:total_num_scheduled_tokens]
        np.add(
            self.input_batch.num_computed_tokens_cpu[req_indices],
            self.query_pos.np[: cu_num_tokens[-1]],
            out=positions_np,
        )
        if resident_target is None:
            block_table.compute_slot_mapping(
                req_indices,
                positions_np[:total_num_scheduled_tokens],
            )

        if self.use_dcp:
            self.dcp_manager.init_batch_info(
                num_scheduled_tokens,
                self.input_batch.num_reqs,
                self.input_batch.num_computed_tokens_cpu,
                self.input_batch.num_prompt_tokens,
            )

        prev_req_id_to_index = self.input_batch.prev_req_id_to_index
        self._compute_prev_positions(num_reqs)
        prev_positions_gpu = None
        if self.use_async_scheduling and self.input_batch.prev_sampled_token_ids is not None and prev_req_id_to_index:
            self.prev_positions.copy_to_gpu(num_reqs)
            prev_positions_gpu = self.prev_positions.gpu[:num_reqs]

        if self.speculative_config and self.use_dcp:
            self.dcp_manager.generate_dcp_mtp_input(
                total_num_scheduled_tokens,
                scheduler_output.num_scheduled_tokens,
                with_prefill,
                self.input_batch,
                self.arange_np,
                req_indices,
                positions_np,
                cu_num_tokens,
                self._draft_token_ids,  # type: ignore[has-type]
                scheduler_output,
                self.num_spec_tokens,
                prev_positions=prev_positions_gpu,
            )

        if self._q4_slots is not None:
            self._q4_step = self._q4_slots.prepare(
                self.input_batch,
                num_scheduled_tokens,
                self._q4_prefix,
                self.requests,
                scheduler_output.scheduled_spec_decode_tokens,
            )
        self.query_lens = torch.from_numpy(num_scheduled_tokens)

        token_indices = positions_np + req_indices * self.input_batch.token_ids_cpu.shape[1]
        token_indices_tensor = torch.from_numpy(token_indices)
        torch.index_select(
            self.input_batch.token_ids_cpu_tensor.flatten(),
            0,
            token_indices_tensor,
            out=self.input_ids.cpu[:total_num_scheduled_tokens],
        )
        if self.enable_prompt_embeds:
            is_token_ids = self.input_batch.is_token_ids_tensor.flatten()
            torch.index_select(
                is_token_ids, 0, token_indices_tensor, out=self.is_token_ids.cpu[:total_num_scheduled_tokens]
            )

        if self.input_batch.req_prompt_embeds and (self.is_multimodal_model or self.enable_prompt_embeds):
            output_idx = 0
            for req_idx in range(num_reqs):
                num_sched = num_scheduled_tokens[req_idx]

                if req_idx not in self.input_batch.req_prompt_embeds:
                    output_idx += num_sched
                    continue

                if num_sched <= 0:
                    output_idx += num_sched
                    continue

                req_embeds = self.input_batch.req_prompt_embeds[req_idx]
                start_pos = self.input_batch.num_computed_tokens_cpu[req_idx]

                if start_pos >= req_embeds.shape[0]:
                    output_idx += num_sched
                    continue

                end_pos = start_pos + num_sched
                actual_end = min(end_pos, req_embeds.shape[0])
                actual_num_sched = actual_end - start_pos

                if actual_num_sched > 0:
                    self.inputs_embeds.cpu[output_idx : output_idx + actual_num_sched].copy_(
                        req_embeds[start_pos:actual_end]
                    )

                output_idx += num_sched

        self.query_start_loc.np[0] = 0
        self.query_start_loc.np[1 : num_reqs + 1] = cu_num_tokens
        if is_rc_device():
            self.query_start_loc.np[num_reqs + 1 :].fill(-1)
        self.query_start_loc.copy_to_gpu()

        if self._has_gdn:
            self.gdn_query_start_loc.np[0] = 0
            self.gdn_query_start_loc.np[1 : num_reqs + 1] = cu_num_tokens
            self.gdn_query_start_loc.np[num_reqs + 1 :].fill(cu_num_tokens[-1])
            self.gdn_query_start_loc.copy_to_gpu()

        torch.add(
            self.input_batch.num_computed_tokens_cpu_tensor[:num_reqs],
            torch.from_numpy(num_scheduled_tokens),
            out=self.optimistic_seq_lens_cpu[:num_reqs],
        )
        self.optimistic_seq_lens_cpu[num_reqs:].fill_(0)

        if not is_rc_device():
            self.query_start_loc.gpu[num_reqs + 1 :].fill_(-1)

        if resident_target is None:
            self._prepare_input_ids(scheduler_output, num_reqs, total_num_scheduled_tokens, cu_num_tokens)
        else:
            self._prepare_resident_target_inputs(resident_target, block_table)
        self._dflash_target_text_mrope = False
        if self.uses_mrope:
            self._dflash_target_text_mrope = self._stage_target_mrope_positions(
                scheduler_output,
                linear_decode_positions=positions_np if resident_target is not None else None,
            )
        num_tokens = [self.requests[r].num_tokens for r in self.input_batch.req_ids]
        num_tokens_np = np.array(num_tokens, dtype=np.int32)
        base_num_reqs = self.input_batch.num_reqs
        num_reqs = base_num_reqs
        discard_requests_mask = self.optimistic_seq_lens_cpu[:num_reqs].numpy() < num_tokens_np

        discard_request_indices = np.nonzero(discard_requests_mask)[0]
        self.num_discarded_requests = len(discard_request_indices)
        self.discard_request_indices.np[: self.num_discarded_requests] = discard_request_indices
        self.discard_request_indices.copy_to_gpu(self.num_discarded_requests)

        self.req_indices.np[:total_num_scheduled_tokens] = req_indices
        self.req_indices.copy_to_gpu(total_num_scheduled_tokens)

        self.query_pos.copy_to_gpu(total_num_scheduled_tokens)
        self.num_scheduled_tokens.np[:num_reqs] = num_scheduled_tokens
        self.num_scheduled_tokens.copy_to_gpu(num_reqs)
        num_scheduled_tokens_gpu = self.num_scheduled_tokens.gpu[:num_reqs]
        if resident_target is None:
            self.positions[:total_num_scheduled_tokens].copy_(
                self._positions_cpu_buf[:total_num_scheduled_tokens],
                non_blocking=True,
            )
            if need_async_num_computed_update:
                self.seq_lens[:num_reqs] = self.num_computed_tokens[:num_reqs] + num_scheduled_tokens_gpu
                if is_rc_device() and self.seq_lens.shape[0] > num_reqs:
                    self.seq_lens[num_reqs:].copy_(
                        self.optimistic_seq_lens_cpu[num_reqs:].to(self.device, non_blocking=True),
                    )
            elif is_rc_device():
                self.seq_lens.copy_(
                    self.optimistic_seq_lens_cpu[: self.seq_lens.shape[0]],
                    non_blocking=True,
                )
            else:
                self.seq_lens[:num_reqs].copy_(
                    self.optimistic_seq_lens_cpu[:num_reqs],
                    non_blocking=True,
                )
        if not is_rc_device():
            self.seq_lens[num_reqs:].fill_(0)

        if (
            self._needs_seq_lens_cpu_sync
            and self.use_async_spec_decode
            and self.valid_sampled_token_count_gpu is not None
            and prev_req_id_to_index
        ):
            # Correct optimistic_seq_lens_cpu on CPU using the asynchronously
            # copied valid-sampled-token counts; avoids an extra NPU->CPU copy
            # of seq_lens and the event.synchronize() in attention metadata.
            # The shared helper synchronizes on the D2H copy event before the
            # host read to avoid consuming stale counts (see its docstring).
            self._correct_optimistic_seq_lens_cpu(num_reqs)

        use_spec_decode = len(scheduler_output.scheduled_spec_decode_tokens) > 0
        if not use_spec_decode:
            if replayssm_sd_enabled(self.vllm_config):
                self.num_decode_draft_tokens.np.fill(-1)
            spec_decode_metadata = None
            num_draft_tokens = None
            num_sampled_tokens = np.ones(num_reqs, dtype=np.int32)
            logits_indices = self.query_start_loc.gpu[1 : num_reqs + 1] - 1
        else:
            num_draft_tokens = np.zeros(num_reqs, dtype=np.int32)
            new_schedule_reqs = [x.req_id for x in scheduler_output.scheduled_new_reqs]
            num_decode_draft_tokens = np.full(num_reqs, -1, dtype=np.int32)
            for (
                req_id,
                draft_token_ids,
            ) in scheduler_output.scheduled_spec_decode_tokens.items():
                req_idx = self.input_batch.req_id_to_index[req_id]
                draft_len = len(draft_token_ids)
                num_draft_tokens[req_idx] = draft_len
                if (self.is_kv_consumer and req_id in new_schedule_reqs) or (
                    self.input_batch.num_computed_tokens_cpu[req_idx] >= self.input_batch.num_prompt_tokens[req_idx]
                ):
                    num_decode_draft_tokens[req_idx] = draft_len
                else:
                    num_decode_draft_tokens[req_idx] = -1

            spec_decode_metadata = self._calc_spec_decode_metadata(
                num_draft_tokens,
                cu_num_tokens,
                resident_drafts=resident_target.token_ids if resident_target is not None else None,
            )
            logits_indices = spec_decode_metadata.logits_indices
            num_sampled_tokens = num_draft_tokens + 1

            self.num_decode_draft_tokens.np[:num_reqs] = num_decode_draft_tokens
            self.num_decode_draft_tokens.np[num_reqs:].fill(-1)
            self.num_decode_draft_tokens.copy_to_gpu()

        self.logits_indices = logits_indices

        if self.lora_config:
            assert np.sum(num_sampled_tokens) <= self.vllm_config.scheduler_config.max_num_batched_tokens
            self.set_active_loras(self.input_batch, num_scheduled_tokens, num_sampled_tokens)
        if lmhead_tp_enable():
            max_num_reqs_across_dp = self.max_num_reqs * self.uniform_decode_query_len
            logits_indices = nn.functional.pad(logits_indices, (0, max_num_reqs_across_dp - logits_indices.shape[0]))

        trace = getattr(self, "_replayssm_trace", None)
        if trace is not None:
            if num_reqs != 1 or self.num_discarded_requests:
                raise ValueError("Replay trace requires one request with an unchunked prompt")
            request_id = self.input_batch.req_ids[0]
            trace.begin(
                request_id,
                scheduler_output.scheduled_spec_decode_tokens.get(request_id, []),
                self.input_batch.num_computed_tokens_cpu[0],
                total_num_scheduled_tokens,
            )
            trace.record["previous_accepted"] = self.num_accepted_tokens.gpu[:1].cpu().item()

        self._trace_dflash("target_input_end", attn_state=attn_state.name)
        return logits_indices, spec_decode_metadata, total_num_scheduled_tokens

    def _stage_target_mrope_positions(
        self, scheduler_output: SchedulerOutput, *, linear_decode_positions: np.ndarray | None = None
    ) -> bool:
        num_reqs = len(self.input_batch.req_ids)
        completion_only = (
            linear_decode_positions is not None
            and not self.is_multimodal_pruning_enabled
            and bool(
                np.all(
                    self.input_batch.num_computed_tokens_cpu[:num_reqs]
                    >= self.input_batch.num_prompt_tokens[:num_reqs]
                )
            )
        )
        if completion_only:
            assert linear_decode_positions is not None
            # Resident decode has a uniform width. Completion positions share
            # three axes but still have one rotary offset per request.
            positions = linear_decode_positions.reshape(num_reqs, -1)
            deltas = np.fromiter(
                (self.requests[req_id].mrope_position_delta for req_id in self.input_batch.req_ids),
                dtype=np.int64,
                count=num_reqs,
            )
            mrope = self.mrope_positions.np[:, :linear_decode_positions.size].reshape(3, *positions.shape)
            np.add(positions, deltas[:, None], out=mrope)
        else:
            self._calc_mrope_positions(scheduler_output)
        self.mrope_positions.gpu.copy_(self.mrope_positions.cpu, non_blocking=True)
        return completion_only

    def _select_resident_target_inputs(self, scheduler_output, num_scheduled_tokens, block_table):
        if (
            not self._dflash_prepare_target_inputs
            or not self._keep_dflash_drafts_on_device
            or self.use_async_scheduling
            or self.num_spec_tokens != 5
            or self.attn_state != AscendAttentionState.SpecDecoding
            or self.use_dcp
            or self.enable_prompt_embeds
            or is_rc_device()
            or self.input_batch.prev_sampled_token_ids is not None
            or getattr(self, "_replayssm_trace", None) is not None
            or len(block_table.block_tables) != 4
        ):
            return None
        snapshot = self._drafts_pending_readback
        scheduled = scheduler_output.scheduled_spec_decode_tokens
        if (
            snapshot is None
            or len(scheduled) != 64
            or snapshot.req_ids != self.input_batch.req_ids
            or snapshot.token_ids.shape != (64, 5)
            or snapshot.token_ids.dtype != torch.int32
            or len(num_scheduled_tokens) != 64
            or not np.all(num_scheduled_tokens == 6)
        ):
            return None
        placeholder = [_DEVICE_DRAFT_PLACEHOLDER] * 5
        for row, req_id in enumerate(snapshot.req_ids):
            resident = self._resident_dflash_drafts.get(req_id)
            if (
                scheduled.get(req_id) != placeholder
                or resident is None
                or resident[0] is not snapshot
                or resident[1] != row
            ):
                return None
        return snapshot

    def _prepare_resident_target_inputs(self, snapshot: _ResidentDraftBatch, block_table) -> None:
        if self._dflash_target_headers is None:
            self._dflash_target_headers = self._make_buffer(2, 64, dtype=torch.int32)
        headers = self._dflash_target_headers
        headers.np[0] = self.input_batch.num_computed_tokens_cpu[:64]
        headers.np[1] = self.input_ids.np[:384:6]
        headers.copy_to_gpu()
        tables = block_table.block_tables
        torch.ops.dflash_310p.prepare_target_(
            headers.gpu,
            snapshot.token_ids,
            [table.get_device_tensor(64) for table in tables],
            [table.block_size for table in tables],
            self.input_ids.gpu[:384],
            self.positions[:384],
            self.seq_lens[:64],
            [table.slot_mapping.gpu[:384] for table in tables],
            7,
        )
        for row, req_id in enumerate(snapshot.req_ids):
            self._resident_dflash_drafts.pop(req_id)
            self._consumed_dflash_drafts[req_id] = snapshot, row, 5
        self._trace_dflash("target_input_device_prepare", rows=64, tokens=384, mrope=self.uses_mrope)

    def _trace_dflash(self, phase: str, **fields) -> None:
        if 0 < self._dflash_trace_step <= self._dflash_trace_limit:
            rank = get_tensor_model_parallel_rank()
            if self._dflash_handoff_mstx:
                sizes = "/".join(str(fields[name]) for name in ("mode", "rows", "tokens") if name in fields)
                label = f"DFV/rank{rank}/step{self._dflash_trace_step}/{phase}/{sizes}"
                torch_npu.npu.mstx.mark(label)
                if phase in ("draft_forward_enqueued", "target_model_submit"):
                    torch_npu.npu.mstx.mark(label + "/device", stream=torch.npu.current_stream())
                return
            if self._dflash_timing_trace:
                fields["host_ns"] = perf_counter_ns()
                fields["epoch_ns"] = time_ns()
            logger.info(
                "310P DFlash stage rank=%d step=%d phase=%s %s",
                rank,
                self._dflash_trace_step,
                phase,
                fields,
            )

    def _trace_dflash_replayssm_sd(self, forward_context) -> None:
        if (
            self._dflash_timing_trace
            or self._dflash_handoff_mstx
            or not 0 < self._dflash_trace_step <= self._dflash_trace_limit
            or self._replayssm_sd_ring_slots is None
        ):
            return
        attn_metadata = forward_context.attn_metadata
        if not isinstance(attn_metadata, dict):
            return
        context = self.compilation_config.static_forward_context
        request_by_slot = {
            self._replayssm_sd_ring_slots.slot_for(req_id): req_id for req_id in self.input_batch.req_ids
        }
        for gid, group in enumerate(self.kv_cache_config.kv_cache_groups):
            for name in group.layer_names:
                metadata = attn_metadata.get(name)
                if getattr(metadata, "replayssm_sd_cursor_status", None) is None:
                    continue
                layer = context[name]
                ring = metadata.replayssm_sd_ring_slots.cpu().tolist()
                rows = len(ring)
                heads = layer.num_v_heads // layer.tp_size
                verify_size = rows * heads * (layer.head_v_dim // VERIFY_TILE_V)
                compact_size = rows * heads * (layer.head_v_dim // COMPACT_TILE_V)
                self._trace_dflash(
                    "replayssm_sd",
                    gid=gid,
                    layer=name,
                    requests=[request_by_slot.get(slot) for slot in ring],
                    checkpoint=metadata.replayssm_sd_block_slots.cpu().tolist(),
                    ring=ring,
                    accepted=metadata.num_accepted_tokens.cpu().tolist(),
                    cursor_accepted=metadata.replayssm_sd_cursor_accepted.cpu().tolist(),
                    reset=metadata.replayssm_sd_reset.cpu().tolist(),
                    lengths=metadata.replayssm_sd_lengths.cpu().tolist(),
                    positions=metadata.replayssm_sd_positions.cpu().tolist(),
                    bases=metadata.replayssm_sd_bases.cpu().tolist(),
                    flush=metadata.replayssm_sd_flush.cpu().tolist(),
                    cursor_status=metadata.replayssm_sd_cursor_status.cpu().tolist(),
                    verify_status=layer._replayssm_sd_verify_status[:verify_size].cpu().unique().tolist(),
                    compact_status=layer._replayssm_sd_compact_status[:compact_size].cpu().unique().tolist(),
                )

    def _can_use_uniform_dflash_sampler(self, spec_decode_metadata) -> bool:
        return (
            self._dflash_target_handoff
            and getattr(self, "_dflash_target_graph", None) is not None
            and spec_decode_metadata is not None
            and not self.num_discarded_requests
            and not self.use_async_scheduling
            and self.speculative_config.rejection_sample_method != "synthetic"
            and not lmhead_tp_enable()
            and isinstance(self.rejection_sampler, AscendRejectionSampler310)
        )

    def _compute_greedy_target_ids(
        self,
        hidden_states: torch.Tensor,
        scheduler_output: SchedulerOutput,
        spec_decode_metadata: SpecDecodeMetadata | None,
    ) -> torch.Tensor | None:
        if (
            not (self.vllm_config.additional_config or {}).get("dflash_sharded_target_argmax", False)
            or scheduler_output.has_structured_output_requests
            or self.lora_config is not None
            or self.num_prompt_logprobs
            or envs.VLLM_COMPUTE_NANS_IN_LOGITS
            or getattr(envs, "VLLM_RAISE_ON_LOGIT_NANS", False)
            or getattr(self, "_replayssm_trace", None) is not None
            or not self._can_use_uniform_dflash_sampler(spec_decode_metadata)
        ):
            return None
        assert spec_decode_metadata is not None
        descriptor = self._dflash_target_graph
        batch = len(spec_decode_metadata.num_draft_tokens)
        if (
            not descriptor.uniform
            or descriptor.num_reqs != batch
            or descriptor.num_tokens != hidden_states.shape[0]
            or hidden_states.shape[0] != batch * (self.num_spec_tokens + 1)
            or not self.rejection_sampler.can_sample_uniform_greedy(
                spec_decode_metadata, self.input_batch.sampling_metadata, self.num_spec_tokens
            )
        ):
            return None
        # Qwen's outer model delegates compute_logits to the language model.
        model = self.get_model()
        if self.model_config.hf_text_config.model_type not in (
            "qwen3_5", "qwen3_5_moe", "qwen3_5_text", "qwen3_5_moe_text"
        ):
            return None
        language_model = getattr(model, "language_model", model)
        lm_head = getattr(language_model, "lm_head", None)
        processor = getattr(language_model, "logits_processor", None)
        if (
            not isinstance(lm_head, AscendParallelLMHead)
            or lm_head.parallel_mode is not VocabParallelMode.STANDARD
            or lm_head.tp_size != 2
            or lm_head.num_added_embeddings
            or not isinstance(processor, AscendLogitsProcessor)
            or not callable(getattr(language_model, "compute_logits_local", None))
            or processor.logits_as_input
            or not processor.use_all_gather
            or processor.scale != 1
            or processor.soft_cap is not None
            or not lm_head.num_embeddings_per_partition < processor.org_vocab_size <= _FP32_EXACT_INTEGER_LIMIT
            or processor.org_vocab_size != lm_head.org_vocab_size
            or processor.org_vocab_size != self.input_batch.vocab_size
        ):
            return None
        # The selection above uses only shared batch and vocabulary metadata.
        # Both ranks enter the same collective even when the last shard is padded.
        self._trace_dflash("target_shard_argmax_begin", logits_rows=hidden_states.shape[0])
        shard = lm_head.shard_indices
        target_ids = vocab_parallel_greedy_ids(
            language_model.compute_logits_local(hidden_states),
            shard.org_vocab_start_index,
            shard.num_org_vocab_padding,
            tensor_model_parallel_all_gather,
        )
        self._trace_dflash("target_shard_argmax_enqueued", rows=target_ids.numel())
        return target_ids

    def _sample(self, logits, spec_decode_metadata, *, greedy_target_ids=None):
        self._uniform_dflash_sample = False
        trace = getattr(self, "_replayssm_trace", None)
        if trace is None or not trace.record:
            projected = logits if greedy_target_ids is None else greedy_target_ids
            assert projected is not None
            audit = getattr(getattr(self, "drafter", None), "precision_audit", None)
            auditing = audit is not None and (audit.remaining or audit.previous is not None)
            if auditing:
                winners = greedy_target_ids
                if winners is None and spec_decode_metadata is not None and audit.previous is not None:
                    # Preserve unprocessed greedy winners before any in-place logit filters.
                    winners = logits[: audit.width].cpu().float().argmax(dim=-1)
            self._trace_dflash("target_sample_begin", logits_rows=projected.shape[0])
            output = None
            if greedy_target_ids is not None or self._can_use_uniform_dflash_sampler(spec_decode_metadata):
                assert spec_decode_metadata is not None
                if self._dflash_greedy_lanes is None:
                    self._dflash_greedy_lanes = torch.arange(
                        self.num_spec_tokens + 1, dtype=torch.int32, device=self.device
                    )
                if greedy_target_ids is None:
                    output = self.rejection_sampler.try_uniform_greedy(
                        spec_decode_metadata, logits, self.input_batch.sampling_metadata,
                        self._dflash_greedy_lanes, self.input_batch.vocab_size,
                    )
                else:
                    target = greedy_target_ids.reshape(-1, self.num_spec_tokens + 1)
                    drafts = spec_decode_metadata.draft_token_ids.reshape(-1, self.num_spec_tokens)
                    output = SamplerOutput(uniform_greedy_verify(target, drafts, self._dflash_greedy_lanes), None)
                if output is not None:
                    self._uniform_dflash_sample = True
                    self._trace_dflash("target_sample_uniform_greedy")
            if self._keep_dflash_drafts_on_device:
                self._read_back_consumed_dflash_drafts(restore_cpu_mirror=output is None)
            if output is None:
                output = super()._sample(logits, spec_decode_metadata)
            if auditing:
                audit.verify(self, spec_decode_metadata, winners, output.sampled_token_ids)
            self._trace_dflash("target_sample_end")
            return output
        if self._keep_dflash_drafts_on_device:
            self._read_back_consumed_dflash_drafts()
        raw_logits = logits.detach().cpu().clone()
        output = super()._sample(logits, spec_decode_metadata)
        observed = output.sampled_token_ids.detach().cpu().clone()
        if trace.expected is not None:
            forced = trace.expected["sampled"]
            if forced.shape != observed.shape:
                raise ValueError(f"Replay trace sampler width mismatch at step {trace.step}")
            output.sampled_token_ids.copy_(forced.to(output.sampled_token_ids.device))
            output.logprobs_tensors = None
        trace.finish(raw_logits, output.sampled_token_ids, observed)
        return output

    def _copy_draft_token_ids_to_cpu(self, scheduler_output: SchedulerOutput, zeros_only: bool = False) -> None:
        if self._dflash_drafts_to_validate is not None:
            raise RuntimeError("DFlash draft copy buffer is still awaiting validation")
        super()._copy_draft_token_ids_to_cpu(scheduler_output, zeros_only=zeros_only)
        if not self._keep_dflash_drafts_on_device:
            return
        for req_id in self._draft_token_req_ids or ():
            self._resident_dflash_drafts.pop(req_id, None)
        tokens = self._draft_token_ids
        descriptor = getattr(self, "_dflash_target_graph", None)
        if (
            zeros_only
            or scheduler_output.has_structured_output_requests
            or getattr(self, "_replayssm_trace", None) is not None
            or not getattr(self.drafter, "device_handoff_enabled", False)
            or not isinstance(tokens, torch.Tensor)
            or tokens.shape != (self.input_batch.num_reqs, self.num_spec_tokens)
            or not self._draft_token_req_ids
        ):
            return

        uniform = self._uniform_dflash_sample and descriptor is not None
        mixed = (
            not uniform
            and self._dflash_mixed_device_draft_ids
            and descriptor is None
            and self.with_prefill
            and not self.use_async_scheduling
            and not self.use_dcp
            and self.num_spec_tokens == 5
            and getattr(self.drafter, "use_dflash2_selector", False)
            and self.input_batch.sampling_metadata.all_greedy
            and tokens.dtype == torch.int64
            and tokens.is_contiguous()
            and tokens.storage_offset() % 4 == 0
            and hasattr(torch.ops.dflash_310p, "patch_draft_ids_")
        )
        if not (uniform or mixed):
            return

        if self._drafts_pending_readback is not None:
            raise RuntimeError("Previous DFlash draft IDs were not validated before the copy buffer was reused")
        # The graph output buffer can be reused before a deferred row returns
        # to the runnable batch. Retain a device snapshot keyed by request ID.
        # The next target can start before host validation. Guard its
        # embedding indices even if the draft graph produced an error marker.
        # Eager DFlash2 returns a fresh gather result. The mixed scatter
        # clamps sentinels during the write. A graph result is reused, so
        # the uniform path still snapshots into separate int32 storage.
        resident_tokens = tokens if mixed else tokens.to(dtype=torch.int32).clamp_min(0)
        snapshot = _ResidentDraftBatch(resident_tokens, self._draft_token_req_ids.copy())
        for row, req_id in enumerate(snapshot.req_ids):
            self._resident_dflash_drafts[req_id] = snapshot, row
        self._drafts_pending_readback = snapshot
        if mixed:
            self._trace_dflash("draft_mixed_device_ids", rows=len(snapshot.req_ids))

    def _device_draft_slots_for_output(self, req_ids: list[str]) -> list[list[int]] | None:
        snapshot = self._drafts_pending_readback if self._keep_dflash_drafts_on_device else None
        config = self.vllm_config
        if (
            snapshot is None
            or config.kv_transfer_config is not None
            or not (config.additional_config or {}).get("dflash_inline_draft_slots", False)
        ):
            return None
        if req_ids == snapshot.req_ids:
            slots = [[_DEVICE_DRAFT_PLACEHOLDER] * self.num_spec_tokens for _ in req_ids]
        else:
            resident = set(snapshot.req_ids)
            slots = [[_DEVICE_DRAFT_PLACEHOLDER] * self.num_spec_tokens if rid in resident else [] for rid in req_ids]
        self._trace_dflash("draft_slots_in_sample_output", rows=len(req_ids))
        return slots

    def _read_back_consumed_dflash_drafts(self, *, restore_cpu_mirror: bool = True) -> None:
        snapshot = self._drafts_pending_readback
        if snapshot is not None:
            if not restore_cpu_mirror and self._defer_inline_draft_validation:
                assert self._dflash_drafts_to_validate is None
                self._dflash_drafts_to_validate = snapshot
            else:
                self._validate_dflash_drafts(snapshot, copy_ready=False, retain_ids=True)
            self._drafts_pending_readback = None
        if not restore_cpu_mirror:
            self._consumed_dflash_drafts.clear()
            return
        # The next forward already has the actual IDs. Keep the CPU mirror
        # consistent for sampling processors and tracing when that batch mixes
        # requests which use the legacy path.
        for req_id, (batch, old_row, count) in self._consumed_dflash_drafts.items():
            assert batch.host_ids is not None
            row = self.input_batch.req_id_to_index[req_id]
            tokens = batch.host_ids[old_row][:count]
            self.input_batch.spec_token_ids[row][:] = tokens
            start = self.input_batch.num_tokens_no_spec[row]
            self.input_batch.token_ids_cpu[row, start : start + count] = tokens
        self._consumed_dflash_drafts.clear()

    def _validate_dflash_drafts(
        self, snapshot: _ResidentDraftBatch, *, copy_ready: bool, retain_ids: bool
    ) -> None:
        assert self.draft_token_ids_event is not None and self.draft_token_ids_cpu is not None
        if not copy_ready:
            self._trace_dflash("draft_deferred_readback_begin")
            self.draft_token_ids_event.synchronize()
            self._trace_dflash("draft_deferred_readback_end")
        width = self.num_spec_tokens if retain_ids else 1
        host_ids = self.draft_token_ids_cpu[: len(snapshot.req_ids), :width].tolist()
        self.drafter.validate_draft_token_ids(host_ids)
        if retain_ids:
            snapshot.host_ids = host_ids

    def _order_dflash_draft_buffer_reuse(self) -> bool:
        if self._dflash_drafts_to_validate is None:
            return False
        # Keep the graph's old output alive on the copy stream before the
        # next replay writes to the same address. This wait is on the device.
        assert self.draft_token_ids_event is not None
        torch.npu.current_stream().wait_event(self.draft_token_ids_event)
        return True

    def _finish_dflash_draft_validation(self, *, sampled_copy_ready: bool) -> None:
        snapshot = self._dflash_drafts_to_validate
        if snapshot is not None:
            retain_ids = any(req_id in self._resident_dflash_drafts for req_id in snapshot.req_ids)
            self._validate_dflash_drafts(snapshot, copy_ready=sampled_copy_ready, retain_ids=retain_ids)
            self._dflash_drafts_to_validate = None

    def _stage_resident_dflash_drafts(self, scheduler_output: SchedulerOutput, cu_num_tokens: np.ndarray) -> None:
        copies: dict[int, tuple[torch.Tensor, list[int], list[int]]] = {}
        for req_id, scheduled in scheduler_output.scheduled_spec_decode_tokens.items():
            if not scheduled or scheduled[0] != _DEVICE_DRAFT_PLACEHOLDER:
                continue
            count = len(scheduled)
            if (
                scheduled.count(_DEVICE_DRAFT_PLACEHOLDER) != count
                or count > self.num_spec_tokens
                or req_id not in self._resident_dflash_drafts
            ):
                raise RuntimeError(f"DFlash device draft IDs missing or invalid for request {req_id}")
            batch, old_row = self._resident_dflash_drafts.pop(req_id)
            self._consumed_dflash_drafts[req_id] = batch, old_row, count
            row = self.input_batch.req_id_to_index[req_id]
            end = int(cu_num_tokens[row])
            _, sources, destinations = copies.setdefault(id(batch), (batch.token_ids, [], []))
            destinations.extend(range(end - count, end))
            start = old_row * self.num_spec_tokens
            sources.extend(range(start, start + count))

        if len(copies) == 1:
            tokens, sources, destinations = next(iter(copies.values()))
            if tokens.dtype == torch.int64:
                end = (max(destinations) + 8) // 8 * 8
                if end <= self.input_ids.gpu.numel():
                    self._patch_mixed_draft_ids(tokens, sources, destinations, end)
                    return

        # Stable batches can reuse the positional scatter index and consume
        # the entire device tensor without indexing individual source rows.
        if len(copies) == 1:
            tokens, sources, destinations = next(iter(copies.values()))
            k = self.num_spec_tokens
            width = k + 1
            rows = tokens.shape[0]
            if (
                tokens.dtype == torch.int32
                and sources == list(range(rows * k))
                and destinations == [row * width + lane for row in range(rows) for lane in range(1, width)]
            ):
                if self._dflash_draft_scatter is None:
                    self._dflash_draft_scatter = torch.arange(
                        self.max_num_reqs * width, dtype=torch.int64, device=self.device
                    ).view(-1, width)[:, 1:].contiguous().flatten()
                self.input_ids.gpu.scatter_(0, self._dflash_draft_scatter[: rows * k], tokens.flatten())
                return

        for tokens, sources, destinations in copies.values():
            indices = torch.tensor(
                (sources, destinations), dtype=torch.int64, pin_memory=self.pin_memory
            ).to(self.device, non_blocking=True)
            values = tokens.flatten().index_select(0, indices[0])
            if values.dtype == torch.int64:
                values = values.masked_fill((values < 0) | (values > torch.iinfo(torch.int32).max), 0).to(torch.int32)
            self.input_ids.gpu.scatter_(0, indices[1], values)

    def _patch_mixed_draft_ids(self, tokens, sources, destinations, end):
        destination_indices = np.asarray(destinations, dtype=np.int32)
        tiles, rows = np.unique(destination_indices // 8, return_inverse=True)
        if self._dflash_mixed_tile_map is None:
            self._dflash_mixed_tile_map = self._make_buffer(
                self.max_num_reqs * self.num_spec_tokens, 16, dtype=torch.int32
            )
        tile_map = self._dflash_mixed_tile_map
        descriptors = tile_map.np[: len(tiles)]
        descriptors[:, 0] = tiles * 8
        descriptors[:, 1:9] = -1
        descriptors[rows, 1 + destination_indices % 8] = sources
        tile_map.copy_to_gpu(len(tiles))
        torch.ops.dflash_310p.patch_draft_ids_(
            tokens, tile_map.gpu[: len(tiles)], self.input_ids.gpu[:end], min(7, len(tiles))
        )

    def take_draft_token_ids(self):
        self._trace_dflash("draft_take_begin")
        snapshot = self._drafts_pending_readback if self._keep_dflash_drafts_on_device else None
        if snapshot is not None:
            self._trace_dflash("draft_device_slots_published", rows=len(snapshot.req_ids))
            self._trace_dflash("draft_take_end")
            return DraftTokenIds(
                snapshot.req_ids,
                [[_DEVICE_DRAFT_PLACEHOLDER] * self.num_spec_tokens for _ in snapshot.req_ids],
            )
        drafts = super().take_draft_token_ids()
        self._trace_dflash("draft_take_end")
        trace = getattr(self, "_replayssm_trace", None)
        if trace is None or trace.request_id is None:
            return drafts
        forced = trace.next_drafts()
        return drafts if forced is None else DraftTokenIds([trace.request_id], [forced])

    @torch.inference_mode()
    def _dummy_run(
        self,
        num_tokens: int,
        with_prefill: bool = False,
        cudagraph_runtime_mode=None,
        force_attention: bool = False,
        uniform_decode: bool = False,
        is_profile: bool = False,
        create_mixed_batch: bool = False,
        allow_microbatching: bool = True,
        skip_eplb: bool = False,
        remove_lora: bool = True,
        is_graph_capturing: bool = False,
        num_active_loras: int = 0,
        profile_seq_lens: int | None = None,
        skip_gdn_state_update: bool = False,
    ):
        temporary_context = self.temporary_modify_uniform_decode_query_len() if uniform_decode else nullcontext()
        # All the spec decoding cases has to run splitfuse op on 310P.
        is_spec_graph_capture = (
            uniform_decode
            and not is_profile
            and self.speculative_config is not None
            and not self.vllm_config.model_config.use_mla
        )
        q4_capture = is_graph_capturing and is_spec_graph_capture and self._q4_slots is not None
        if q4_capture:
            import psutil

            # Sample before entering either graph. Querying the device after
            # an aborted capture can mask the original error with EE1016.
            host = psutil.virtual_memory()
            logger.info(
                "310P Qwen4 capture rank=%d method=%s tokens=%d host_free_mib=%d host_available_mib=%d",
                get_tensor_model_parallel_rank(),
                self.speculative_config.method,
                num_tokens,
                host.free >> 20,
                host.available >> 20,
            )
        with temporary_context:
            self._q4_dummy = True
            self._q4_uniform_dummy = uniform_decode and not is_profile and not self.model_config.enforce_eager
            self._spec_dummy_capture = is_spec_graph_capture
            try:
                return super()._dummy_run(
                    num_tokens=num_tokens,
                    with_prefill=with_prefill,
                    cudagraph_runtime_mode=cudagraph_runtime_mode,
                    force_attention=force_attention,
                    uniform_decode=uniform_decode,
                    is_profile=is_profile,
                    create_mixed_batch=create_mixed_batch,
                    allow_microbatching=allow_microbatching,
                    skip_eplb=skip_eplb,
                    remove_lora=remove_lora,
                    is_graph_capturing=is_graph_capturing,
                    num_active_loras=num_active_loras,
                    profile_seq_lens=profile_seq_lens,
                    skip_gdn_state_update=skip_gdn_state_update,
                )
            except RuntimeError as exc:
                if q4_capture and "207001" in str(exc):
                    logger.error(
                        "310P Qwen4 capture failed (207001) at tokens=%d. Check the first Runtime plog error. "
                        "HostMemAlloc drvRetCode=6 followed by H2DMemCopy DMA lookup failure indicates "
                        "host allocation pressure, even with free HBM. Reserve host RAM for driver buffers "
                        "and restart the worker. For DevMemAlloc failures check the HBM budget instead.",
                        num_tokens,
                    )
                raise
            finally:
                self._spec_dummy_capture = False
                self._q4_dummy = False
                self._q4_uniform_dummy = False

    def _model_forward(
        self,
        num_tokens_padded: int,
        input_ids: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **model_kwargs: dict[str, Any],
    ):
        assert self.model is not None
        forward_context = get_forward_context()
        assert forward_context is not None
        if self.uses_mrope:
            assert positions is not None
            self._trace_dflash("target_mrope_begin")
            text_mrope = prepare_mrope_cos_sin_slices_from_runner(
                self,
                positions,
                shared_positions=(
                    self._dflash_target_text_mrope
                    and num_tokens_padded == 384
                    and forward_context.cudagraph_runtime_mode == CUDAGraphMode.FULL
                    and not forward_context.capturing
                ),
            )
            self._trace_dflash("target_mrope_enqueued", device_kernel=text_mrope)
        self._trace_dflash(
            "target_forward_begin",
            tokens=num_tokens_padded,
            mode=forward_context.cudagraph_runtime_mode.name,
        )
        if self.speculative_config is not None and self.speculative_config.method == "dflash":
            self._dflash_target_graph = None
            if self.compilation_config.cudagraph_mode == CUDAGraphMode.FULL_DECODE_ONLY:
                # Record the original forward in ACLGraph, as the drafter does.
                # Memory profiling also runs this forward with prefill shapes.
                forward_context.skip_compiled = True
                if forward_context.cudagraph_runtime_mode == CUDAGraphMode.FULL:
                    descriptor = forward_context.batch_descriptor
                    if not isinstance(self.model, ACLGraphWrapper) or descriptor is None:
                        raise RuntimeError("310P DFlash target FULL requires an ACLGraph wrapper and descriptor")
                    graph = self.model.concrete_aclgraph_entries.get(descriptor)
                    if graph is not None and graph.aclgraph is not None:
                        self._dflash_target_graph = descriptor
                        if (
                            self._dflash_target_handoff
                            and not self.use_async_scheduling
                            and not self.enable_enpu
                            and not forward_context.capturing
                            and not graph.aclgraph.tasks
                        ):
                            # MRv1 310P overrides the base forward that normally
                            # binds the attention backend to the graph wrapper.
                            self.model.set_attn_backend(self.attn_backend)
        if self._q4_slots is not None:
            from vllm_ascend._310p.ops.qwen4_state import DecodeInputs, Step, WindowInputs

            forward_context.skip_compiled = True
            forward_context.qwen4_decode = None

            if self._q4_dummy:
                step = Step.profile(num_tokens_padded, self._q4_slots.eos)
            else:
                step, self._q4_step = self._q4_step, None
                if step is None or step.rows[-1].end > num_tokens_padded:
                    raise RuntimeError("Qwen4 real batch has inconsistent request metadata")
            if self.speculative_config is not None and not step.dummy:
                from dataclasses import replace

                step = replace(
                    step,
                    rows=tuple(
                        replace(
                            row,
                            history_offset=int(self.input_batch.num_accepted_tokens_cpu[i]) - 1
                            if row.previous_start is not None
                            else 0,
                        )
                        for i, row in enumerate(step.rows)
                    ),
                )
                if self.speculative_config.method == "mtp":
                    self._q4_draft_step = step
                self._q4_decode_active = forward_context.cudagraph_runtime_mode == CUDAGraphMode.FULL
                if self._q4_decode_active:
                    logger.info_once("310P Qwen4 target FULL decode tokens=%d", num_tokens_padded, scope="local")
            forward_context.qwen4_step = step
            model_kwargs.update(query_start_loc=step.offsets, ngram_context=step.history)
            if input_ids is None:
                input_ids = self.input_ids.gpu[:num_tokens_padded]
            if self._q4_uniform_dummy or forward_context.cudagraph_runtime_mode == CUDAGraphMode.FULL:
                if self._q4_decode is None:
                    dims = (self.scheduler_config.max_num_seqs, self.model_config.max_model_len, input_ids.device)
                    self._q4_decode = (
                        WindowInputs(*dims, self.num_spec_tokens + 1) if self.num_spec_tokens else DecodeInputs(*dims)
                    )
                self._q4_decode.prepare(
                    step,
                    num_tokens_padded,
                    self.get_model(),
                    input_ids,
                    len(self._q4_prefix.ends) if self._q4_prefix is not None else None,
                )
                forward_context.qwen4_decode = self._q4_decode
                if step.dummy and self.num_spec_tokens and self.speculative_config.method == "mtp":
                    if not hasattr(self, "_q4_windows"):
                        dims = (self.scheduler_config.max_num_seqs, self.model_config.max_model_len, input_ids.device)
                        self._q4_windows = [
                            WindowInputs(*dims, width, draft=True)
                            for width in [1 + self.num_spec_tokens] + [1] * (self.num_spec_tokens - 1)
                        ]
                    for window in self._q4_windows:
                        window.stage(step, num_tokens_padded // (1 + self.num_spec_tokens) * window.width)
        model_inputs: dict[str, Any] = {
            "input_ids": input_ids,
            "positions": positions,
            "intermediate_tensors": intermediate_tensors,
            "inputs_embeds": inputs_embeds,
            **model_kwargs,
        }
        trace_eager = (
            self._dflash_timing_trace
            and 0 < self._dflash_trace_step <= self._dflash_trace_limit
            and forward_context.cudagraph_runtime_mode == CUDAGraphMode.NONE
        )
        if trace_eager:
            forward_context.prefill_projection_hits = {}
        run_model = partial(self.model, **model_inputs)
        trace = getattr(self, "_replayssm_trace", None)
        if trace is not None and trace.record:
            if input_ids is None:
                raise ValueError("Replay trace requires text token inputs")
            with trace.forward(input_ids):
                return run_model()
        target_descriptor = getattr(self, "_dflash_target_graph", None)
        device_metadata_replay = (
            target_descriptor is not None
            and self._dflash_target_handoff
            and not self.use_async_scheduling
            and not self.enable_enpu
            and not forward_context.capturing
            and isinstance(self.model, ACLGraphWrapper)
            and self.model.can_replay_device_metadata(target_descriptor)
        )
        update_before_replay = (
            self.speculative_config is not None
            and not self.enable_enpu
            and forward_context.cudagraph_runtime_mode == CUDAGraphMode.FULL
            and not forward_context.capturing
            and hasattr(self, "update_stream")
        )

        if device_metadata_replay:
            # Target inputs and graph are submitted on the current stream.
            # Accepted counts and cache maintenance keep their own ordering.
            self._trace_dflash("target_model_submit")
            hidden_states = run_model(_replay_device_metadata=True)
            self._trace_dflash("target_device_metadata_replay")
        elif self.enable_enpu or update_before_replay:
            if update_before_replay:
                self._trace_dflash("target_graph_update_wait_begin")
                torch.npu.current_stream().synchronize()
                self._trace_dflash("target_graph_update_wait_end")
            self._update_full_graph_params_if_needed(
                forward_context,
                num_tokens_padded,
            )
            if update_before_replay:
                torch.npu.current_stream().wait_stream(self.update_stream)
            self._trace_dflash("target_model_submit")
            hidden_states = run_model()
        else:
            self._trace_dflash("target_model_submit")
            hidden_states = run_model()
            self._update_full_graph_params_if_needed(
                forward_context,
                num_tokens_padded,
            )

        if self._q4_prefix is not None and not self._q4_dummy:
            # MTP publishes after the draft has updated its own index.
            if self.speculative_config is None or self.speculative_config.method != "mtp":
                self._q4_prefix.publish(forward_context.qwen4_step)
            if self._q4_prefix.hits:
                logger.info_once("310P Qwen4 prefix restored PLE and QSA pages", scope="process")

        if trace_eager:
            from vllm_ascend._310p.attention.splitfuse_prefill import prefill_schedule_groups

            self._trace_dflash(
                "target_forward_enqueued", prefill_projection_hits=forward_context.prefill_projection_hits
            )
            draft_model = getattr(getattr(self, "drafter", None), "model", None)
            get_draft_layers = getattr(draft_model, "get_draft_kv_cache_layer_names", None)
            groups = prefill_schedule_groups(forward_context, get_draft_layers() if get_draft_layers else ())
            if groups:
                self._trace_dflash("target_attention_groups", groups=groups)
        else:
            self._trace_dflash("target_forward_enqueued")
        self._trace_dflash_replayssm_sd(forward_context)
        descriptor = getattr(self, "_dflash_target_graph", None)
        if descriptor is not None and descriptor.num_tokens not in self._dflash_reported_replays:
            self._dflash_reported_replays.add(descriptor.num_tokens)
            logger.info(
                "310P DFlash graph replay component=target rank=%d tokens=%d",
                get_tensor_model_parallel_rank(),
                descriptor.num_tokens,
            )
        return hidden_states

    def _check_and_update_cudagraph_mode(
        self,
        attention_backends,
        kv_cache_groups,
    ) -> None:
        # 910B does not need this branch because runner/dispatcher query_len are
        # naturally consistent there. 310P ngram needs temporary alignment.
        with self.temporary_modify_uniform_decode_query_len():
            super()._check_and_update_cudagraph_mode(attention_backends, kv_cache_groups)

    def _init_kv_zero_meta(self) -> None:
        """310P uses torch zeroing because Triton is not available."""
        self._kv_block_zeroer = AscendKVBlockZeroer310(self.device, self.pin_memory)
        self._kv_block_zeroer.init_meta(
            attn_groups_iter=self._kv_cache_spec_attn_group_iterator(),
            kernel_block_sizes=self.kernel_block_sizes,
            cache_dtype=self.cache_config.cache_dtype,
            runner_only_attn_layers=self.runner_only_attn_layers,
            static_forward_context=(self.compilation_config.static_forward_context),
        )

    def initialize_kv_cache_tensors(
        self,
        kv_cache_config: KVCacheConfig,
        kernel_block_sizes: list[int] | None = None,
        kv_cache_allocation_context: AbstractContextManager | None = None,
    ) -> dict[str, torch.Tensor]:
        """
        Override the base class method.
        Initialize the memory buffer for KV cache.

        Args:
            kv_cache_config: The KV cache config
            kv_cache_allocation_context: Sleep-mode pool used only for discardable
            KV backing allocations. Sharing and bind stay outside.
        Returns:
            Dict[str, torch.Tensor]: A map between layer names to their
            corresponding memory buffer for KV cache.
        """
        # 310P limitation: KV transfer is not supported
        if self.vllm_config.kv_transfer_config is not None:
            logger.error("KV cache transfer is not supported.")
            raise ValueError("KV cache transfer is not supported for 310P.")
        if self.use_sparse:
            logger.error("Deepseek Sparse Attention is not supported.")
            raise ValueError("Deepseek Sparse Attention is not supported for 310P.")
        if self.model_config.use_mla:
            logger.error("MLAAttention is not supported.")
            raise ValueError("MLAAttention is not supported for 310P.")
        allocation_context = kv_cache_allocation_context or nullcontext()
        with allocation_context:
            kv_caches = self._allocate_kv_cache_tensors(kv_cache_config)
        # Set up cross-layer KV cache sharing
        for layer_name, target_layer_name in self.shared_kv_cache_layers.items():
            logger.debug("%s reuses KV cache of %s", layer_name, target_layer_name)
            kv_caches[layer_name] = kv_caches[target_layer_name]

        from vllm.v1.worker.utils import bind_kv_cache

        bind_kv_cache(kv_caches, self.compilation_config.static_forward_context, self.kv_caches)
        return kv_caches

    def _allocate_kv_cache_tensors(self, kv_cache_config: KVCacheConfig) -> dict[str, torch.Tensor]:
        """
        Initializes the KV cache size. The buffer needs to be reshaped to the desired shape before being used by
        the models.

        Args:
            kv_cache_config: The KV cache config
        Returns:
            dict[str, torch.Tensor]: A map between layer names to their
            corresponding memory buffer.
        """
        # init kv cache tensors
        kv_cache: dict[str, list[torch.Tensor] | tuple[torch.Tensor, torch.Tensor]] = {}
        groups = kv_cache_config.kv_cache_groups
        q4_pc = self._q4_slots is not None and self.cache_config.enable_prefix_caching
        q4_padding = 0
        shared = dflash_shared_kv_layout(self.vllm_config, groups)
        private_pages = get_310p_dflash_private_page_bytes(self.vllm_config, groups) if shared is None else None
        layout_resolver = getattr(self.cache_config, "get_resolved_kv_cache_layout", None)
        share_slots = shared.state_slots if shared is not None else {}
        if shared is None and private_pages is None and callable(layout_resolver):
            share_slots = get_310p_shared_cache_slots(groups, layout_resolver(), qwen4_prefix=q4_pc)
        mamba_slot_caches: dict[int, list[torch.Tensor]] = {}
        attention_slot_caches: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        # get kv cache spec for each layer
        layer_kv_cache_spec: dict[str, KVCacheSpec] = {}
        for group_kv_cache_spec in kv_cache_config.kv_cache_groups:
            for layer_name in group_kv_cache_spec.layer_names:
                layer_kv_cache_spec[layer_name] = group_kv_cache_spec.kv_cache_spec
        # Allocate kv cache buffers according to the kv_cache_config and kv_cache_spec
        for kv_cache_tensor in kv_cache_config.kv_cache_tensors:
            shared_names = get_kv_cache_tensor_layers(kv_cache_tensor)
            for idx in range(len(shared_names)):
                layer_name = shared_names[idx]
                if layer_name in self.runner_only_attn_layers:
                    continue
                if "linear_attn" in layer_name and layer_name not in kv_cache:
                    cache_spec = layer_kv_cache_spec[layer_name]
                    assert isinstance(cache_spec, MambaSpec)
                    # vLLM #51718 packs all group layers into one tensor on main;
                    # MambaSpec.page_size_bytes is per-layer, so num_blocks times
                    # it is the per-layer byte count (matching v0.28.0's size).
                    num_blocks = kv_cache_config.num_blocks
                    page_bytes = (
                        cache_spec.real_page_size_bytes
                        if shared is not None or private_pages is not None or q4_pc
                        else cache_spec.page_size_bytes
                    )
                    per_layer_size = num_blocks * page_bytes
                    # Standardized descriptors name each layer separately.
                    # Compatible Mamba groups reuse one state cache per slot.
                    for layer_name_inner in shared_names:
                        if "linear_attn" in layer_name_inner:
                            slot = share_slots.get(layer_name_inner)
                            if slot is not None and slot in mamba_slot_caches:
                                kv_cache[layer_name_inner] = mamba_slot_caches[slot]
                                continue
                            # Reclaim only backing actually allocated, once per shared slot.
                            if q4_pc:
                                q4_padding += cache_spec.page_size_bytes - page_bytes
                            raw_tensor = torch.zeros(per_layer_size, dtype=torch.int8, device=self.device)
                            state_tensors = []
                            target_idx = 0
                            start_idx = 0
                            for shape, dtype in zip(cache_spec.shapes, cache_spec.dtypes):
                                target_shape = (num_blocks, *shape)
                                target_idx += math.prod(target_shape) * get_dtype_size(dtype)
                                tensor = raw_tensor[start_idx:target_idx].view(dtype).view(target_shape)
                                start_idx = target_idx
                                state_tensors.append(tensor)
                            kv_cache[layer_name_inner] = state_tensors
                            if slot is not None:
                                mamba_slot_caches[slot] = state_tensors
                elif "attn" in layer_name and layer_name not in kv_cache:
                    kv_cache_spec = layer_kv_cache_spec[layer_name]
                    assert isinstance(kv_cache_spec, AttentionSpec)
                    assert kv_cache_tensor.size % kv_cache_spec.page_size_bytes == 0
                    num_blocks = kv_cache_tensor.size // kv_cache_spec.page_size_bytes
                    # vLLM #51718 packs all group layers into one tensor;
                    # kv_cache_config.num_blocks is the per-layer block count.
                    num_blocks = kv_cache_config.num_blocks
                    assert num_blocks >= kv_cache_config.num_blocks
                    # Page attention operation on 310P limits block_size * head_size <= 128 * 128
                    supported_sizes = [
                        support_size
                        for support_size in self.attn_backend.get_supported_kernel_block_sizes()
                        if support_size * kv_cache_spec.head_size <= _ATTENTION_BLOCK_SIZE_LIMIT
                        and kv_cache_spec.block_size % support_size == 0
                    ]
                    if supported_sizes:
                        block_size = supported_sizes[0]
                        block_size_chunk = kv_cache_spec.block_size // block_size
                        kv_cache_shape = self.attn_backend.get_kv_cache_shape(
                            num_blocks * block_size_chunk,
                            block_size,
                            kv_cache_spec.num_kv_heads,
                            kv_cache_spec.head_size,
                        )
                    else:
                        kv_cache_shape = self.attn_backend.get_kv_cache_shape(
                            num_blocks, kv_cache_spec.block_size, kv_cache_spec.num_kv_heads, kv_cache_spec.head_size
                        )
                    k_shape = kv_cache_shape[1:]
                    v_shape = k_shape
                    dtype = kv_cache_spec.dtype
                    # Packed descriptors may include both target and draft. Use
                    # each layer's own head width when allocating shared NZ slots.
                    names_to_allocate = (layer_name,) if shared is not None else shared_names
                    for layer_name_inner in names_to_allocate:
                        if "attn" in layer_name_inner and "linear_attn" not in layer_name_inner:
                            slot = shared.attention_slots[layer_name_inner] if shared is not None else None
                            if slot is not None and slot in attention_slot_caches:
                                key, value = attention_slot_caches[slot]
                                # The global pool assigns an ID to only one group
                                # at a time. Equal bytes per ID keep NZ views disjoint
                                # across groups even when kernel page sizes differ.
                                assert key.numel() == math.prod(k_shape) and key.dtype == dtype
                                key_view, value_view = key.view(k_shape), value.view(v_shape)
                                if (
                                    key_view.data_ptr() != key.data_ptr()
                                    or value_view.data_ptr() != value.data_ptr()
                                    or torch_npu.get_npu_format(key_view) != self._acl_format
                                    or torch_npu.get_npu_format(value_view) != self._acl_format
                                ):
                                    raise RuntimeError(
                                        f"310P DFlash shared KV lost its NZ backing for {layer_name_inner}"
                                    )
                                kv_cache[layer_name_inner] = (key_view, value_view)
                                continue
                            pair = (
                                torch_npu.empty_with_format(
                                    size=k_shape, dtype=dtype, device=self.device, acl_format=self._acl_format
                                ),
                                torch_npu.empty_with_format(
                                    size=v_shape, dtype=dtype, device=self.device, acl_format=self._acl_format
                                ),
                            )
                            kv_cache[layer_name_inner] = pair
                            if slot is not None:
                                attention_slot_caches[slot] = pair
        if q4_pc:
            from vllm.v1.kv_cache_interface import FullAttentionSpec

            from vllm_ascend._310p.ops.qwen4_state import PrefixPages

            full = [i for i, group in enumerate(groups) if isinstance(group.kv_cache_spec, FullAttentionSpec)]
            ple = [(i, g) for i, g in enumerate(groups) if any(n.endswith(".ple") for n in g.layer_names)]
            if len(full) != 1 or len(ple) != 1 or len(ple[0][1].layer_names) != 1:
                raise RuntimeError("Qwen4 prefix caching requires one attention and one PLE group")
            ple_gid, ple_group = ple[0]
            short = ple_group.kv_cache_spec
            ple_width = 9 + self.num_spec_tokens
            if tuple(short.shapes) != ((ple_width, 8192),) or tuple(short.dtypes) != (torch.float16,):
                raise RuntimeError(f"Unsupported Qwen4 PLE layout: {short}")
            blocks = kv_cache_config.num_blocks
            kv_cache[ple_group.layer_names[0]] = [
                torch.zeros(
                    (blocks + self.scheduler_config.max_num_seqs, ple_width, 8192), dtype=torch.half, device=self.device
                )
            ]
            size = groups[full[0]].kv_cache_spec.block_size
            if any(group.kv_cache_spec.block_size != size for group in groups):
                raise RuntimeError("Qwen4 prefix caching needs aligned GDN and attention pages")
            layers = list(self.get_model().language_model.model.layers)
            if self.speculative_config is not None and self.speculative_config.method == "mtp":
                layers.extend(self.drafter.model.model.layers)
            self._q4_prefix = PrefixPages(
                layers,
                full[0],
                ple_gid,
                size,
                blocks,
                q4_padding - short.real_page_size_bytes,
            )
            logger.info(
                "310P Qwen4 prefix group=%d ple_group=%d block_size=%d blocks=%d "
                "PLE/QSA bytes/block=%d GDN padding/block=%d",
                full[0],
                ple_gid,
                size,
                blocks,
                short.real_page_size_bytes + self._q4_prefix.page_bytes,
                q4_padding,
            )
        layer_names = set()
        for group in kv_cache_config.kv_cache_groups:
            for layer_name in group.layer_names:
                if layer_name in self.runner_only_attn_layers:
                    continue
                layer_names.add(layer_name)
        assert layer_names == set(kv_cache.keys()), "Some layers are not correctly initialized"
        if shared is not None:
            # The 2k/400 comparison includes the configured lookahead.
            workload_length = min(2048 + 400 + self.num_spec_tokens, self.max_model_len)
            blocks = dflash_blocks_per_request(groups, workload_length)
            logger.info(
                "310P DFlash shared KV allocation rank=%d pool_blocks=%d physical_bytes_per_pool_block=%d "
                "state_slots=%d attention_slots=%d workload_tokens=%d blocks_per_request=%d estimated_concurrency=%d "
                "groups(gid, type, layers, block_tokens, real_page_bytes, speculative_blocks)=%s",
                get_tensor_model_parallel_rank(),
                kv_cache_config.num_blocks,
                shared.bytes_per_pool_block,
                len(mamba_slot_caches),
                len(attention_slot_caches),
                workload_length,
                blocks,
                (kv_cache_config.num_blocks - 1) // blocks,
                [
                    (
                        gid,
                        type(group.kv_cache_spec).__name__,
                        len(group.layer_names),
                        group.kv_cache_spec.block_size,
                        group.kv_cache_spec.real_page_size_bytes,
                        getattr(group.kv_cache_spec, "num_speculative_blocks", 0),
                    )
                    for gid, group in enumerate(groups)
                ],
            )
        elif private_pages is not None:
            logger.info(
                "310P DFlash KV allocation rank=%d pool_blocks=%d groups "
                "(gid, type, layers, block_tokens, planner_page_bytes, backing_page_bytes, speculative_blocks)=%s",
                get_tensor_model_parallel_rank(),
                kv_cache_config.num_blocks,
                [
                    (
                        gid,
                        type(group.kv_cache_spec).__name__,
                        len(group.layer_names),
                        group.kv_cache_spec.block_size,
                        group.kv_cache_spec.page_size_bytes,
                        page_bytes,
                        getattr(group.kv_cache_spec, "num_speculative_blocks", 0),
                    )
                    for gid, (group, page_bytes) in enumerate(zip(groups, private_pages))
                ],
            )
        return kv_cache

    # Override this function because of tensor.copy_(other) accuracy issue.
    # TODO: This override will be removed after tensor.copy_(other) accuracy issue is resolved.
    def _prepare_input_ids(
        self,
        scheduler_output: SchedulerOutput,
        num_reqs: int,
        total_num_scheduled_tokens: int,
        cu_num_tokens: np.ndarray,
    ) -> None:
        """Prepare the input IDs for the current batch.

        Carefully handles the `prev_sampled_token_ids` which can be cached
        from the previous engine iteration, in which case those tokens on the
        GPU need to be copied into the corresponding slots into input_ids."""

        if self.input_batch.prev_sampled_token_ids is None:
            # Normal scheduling case
            self.input_ids.copy_to_gpu(total_num_scheduled_tokens)
            if self._keep_dflash_drafts_on_device:
                self._stage_resident_dflash_drafts(scheduler_output, cu_num_tokens)
            if self.enable_prompt_embeds:
                self.inputs_embeds.copy_to_gpu(total_num_scheduled_tokens)
                self.is_token_ids.copy_to_gpu(total_num_scheduled_tokens)
            return

        # Async scheduling case, where some decode requests from the previous
        # iteration won't have entries in input_ids_cpu and need to be copied
        # on the NPU from prev_sampled_token_ids.
        prev_req_id_to_index = self.input_batch.prev_req_id_to_index
        assert prev_req_id_to_index is not None
        sample_flattened_indices: list[int] = []
        spec_flattened_indices: list[int] = []
        prev_common_req_indices: list[int] = []
        prev_draft_token_indices: list[int] = []
        indices_match = True
        max_flattened_index = -1
        total_num_spec_tokens = 0
        scheduled_spec_tokens = scheduler_output.scheduled_spec_decode_tokens

        for req_id, cur_index in self.input_batch.req_id_to_index.items():
            if (prev_index := prev_req_id_to_index.get(req_id)) is not None:
                prev_common_req_indices.append(prev_index)
                draft_len = len(scheduled_spec_tokens.get(req_id, ()))
                total_num_spec_tokens += draft_len
                flattened_index = int(cu_num_tokens[cur_index]) - 1
                sample_flattened_indices.append(flattened_index - draft_len)
                spec_flattened_indices.extend(range(flattened_index - draft_len + 1, flattened_index + 1))
                start = prev_index * self.num_spec_tokens
                prev_draft_token_indices.extend(range(start, start + draft_len))
                indices_match &= prev_index == flattened_index
                max_flattened_index = max(max_flattened_index, flattened_index)
        num_common_tokens = len(sample_flattened_indices)
        total_without_spec = total_num_scheduled_tokens - total_num_spec_tokens
        if num_common_tokens < total_without_spec:
            self.input_ids.copy_to_gpu(total_num_scheduled_tokens)
            if self.enable_prompt_embeds:
                self.inputs_embeds.copy_to_gpu(total_num_scheduled_tokens)
                self.is_token_ids.copy_to_gpu(total_num_scheduled_tokens)
        if num_common_tokens == 0:
            return
        if indices_match and max_flattened_index == (num_common_tokens - 1):
            # NOTE: Override the copy_ function here
            indices = torch.arange(num_common_tokens, device=self.input_ids.gpu.device)
            source = self.input_batch.prev_sampled_token_ids[:num_common_tokens, 0]
            self.input_ids.gpu.index_copy_(0, indices, source)
            if self.enable_prompt_embeds:
                self.is_token_ids.gpu[:num_common_tokens] = True
            return
        # Upload the index tensors asynchronously so the scatter can be non-blocking.
        sampled_tokens_index_tensor = torch.tensor(
            sample_flattened_indices, dtype=torch.int64, pin_memory=self.pin_memory
        ).to(self.device, non_blocking=True)
        prev_common_req_indices_tensor = torch.tensor(
            prev_common_req_indices, dtype=torch.int64, pin_memory=self.pin_memory
        ).to(self.device, non_blocking=True)
        self.input_ids.gpu.scatter_(
            dim=0,
            index=sampled_tokens_index_tensor,
            src=self.input_batch.prev_sampled_token_ids[prev_common_req_indices_tensor, 0],
        )
        # Scatter the draft tokens after the sampled tokens are scattered.
        if self._draft_token_ids is None or not spec_flattened_indices:
            return
        assert isinstance(self._draft_token_ids, torch.Tensor)
        draft_tokens_index_tensor = torch.tensor(
            spec_flattened_indices, dtype=torch.int64, pin_memory=self.pin_memory
        ).to(self.device, non_blocking=True)
        prev_draft_token_indices_tensor = torch.tensor(
            prev_draft_token_indices, dtype=torch.int64, pin_memory=self.pin_memory
        ).to(self.device, non_blocking=True)
        draft_token_ids = self._draft_token_ids.to(dtype=torch.int32)
        self.input_ids.gpu.scatter_(
            dim=0,
            index=draft_tokens_index_tensor,
            src=draft_token_ids.flatten()[prev_draft_token_indices_tensor],
        )

    def may_reinitialize_input_batch(
        self,
        kv_cache_config: KVCacheConfig,
        kernel_block_sizes: list[int] | None = None,
    ) -> None:
        """
        Re-initialize the input batch if the block sizes are different from
        `[self.cache_config.block_size]`. This usually happens when there
        are multiple KV cache groups.

        Args:
            kv_cache_config: The KV cache configuration.
        """
        # Generate kernel_block_sizes that matches each block_size
        # For attention backends that support virtual block splitting,
        # use the supported block sizes from the backend
        # For other backends (like Mamba), use [0] (no splitting)
        block_sizes = []
        self.kernel_block_sizes = []
        kv_cache_specs = []
        for kv_cache_group_id, kv_cache_group in enumerate(kv_cache_config.kv_cache_groups):
            kv_cache_spec = kv_cache_group.kv_cache_spec
            if isinstance(kv_cache_spec, UniformTypeKVCacheSpecs):
                kv_cache_spec = next(iter(kv_cache_spec.kv_cache_specs.values()))
            if isinstance(kv_cache_spec, EncoderOnlyAttentionSpec):
                continue
            kv_cache_specs.append(kv_cache_spec)
            block_sizes.append(kv_cache_spec.block_size)
            if isinstance(kv_cache_spec, AttentionSpec):
                try:
                    attn_groups = self.attn_groups[kv_cache_group_id]
                    backend = attn_groups[0].backend
                    # Page attention operation on 310P limits block_size * head_size <= 128 * 128
                    supported_sizes = [
                        support_size
                        for support_size in backend.get_supported_kernel_block_sizes()
                        if support_size * kv_cache_spec.head_size <= _ATTENTION_BLOCK_SIZE_LIMIT
                        and kv_cache_spec.block_size % support_size == 0
                    ]
                    kernel_block_size_list = supported_sizes if supported_sizes else [self.cache_config.block_size]
                except IndexError:
                    kernel_block_size_list = [self.cache_config.block_size]
                self.kernel_block_sizes.append(kernel_block_size_list)
            else:
                self.kernel_block_sizes.append([0])

        max_num_blocks = []
        max_model_len = max(self.max_model_len, self.max_encoder_len)
        dcp_world_size = get_decode_context_model_parallel_world_size()
        for kv_cache_spec in kv_cache_specs:
            max_num_blocks_per_req = cdiv(max_model_len, kv_cache_spec.block_size * dcp_world_size)
            if isinstance(kv_cache_spec, MambaSpec):
                mamba_blocks_per_req = (
                    max_num_blocks_per_req if self.cache_config.enable_prefix_caching else 1
                ) + kv_cache_spec.num_speculative_blocks
                max_num_blocks_per_req = max(max_num_blocks_per_req, mamba_blocks_per_req)
            max_num_blocks.append(max_num_blocks_per_req)

        # Backend selection may update cache_config.block_size after the
        # initial input batch is created. Compare against its original size,
        # otherwise a 128-token table can survive a switch to 64-token caches.
        if (
            block_sizes != [self.block_size]
            or self.kernel_block_sizes != [[self.block_size]]
            or len(kv_cache_config.kv_cache_groups) > 1
        ):
            assert self.offload_config.uva.cpu_offload_gb == 0, (
                "Cannot re-initialize the input batch when CPU weight "
                "offloading is enabled. See https://github.com/vllm-project/vllm/pull/18298 "  # noqa: E501
                "for more details."
            )
            self.input_batch = NPUInputBatch(
                max_num_reqs=self.max_num_reqs,
                max_model_len=max_model_len,
                max_num_batched_tokens=self.max_num_tokens,
                device=self.device,
                pin_memory=self.pin_memory,
                vocab_size=self.model_config.get_vocab_size(),
                block_sizes=block_sizes,
                is_spec_decode=bool(self.vllm_config.speculative_config),
                logitsprocs=self.input_batch.logitsprocs,
                is_pooling_model=self.is_pooling_model,
                num_speculative_tokens=(
                    self.vllm_config.speculative_config.num_speculative_tokens
                    if self.vllm_config.speculative_config
                    else 0
                ),
                kernel_block_sizes=self.kernel_block_sizes,
                max_num_blocks_per_req=max_num_blocks,
                kv_cache_groups=kv_cache_config.kv_cache_groups,
                cp_kv_cache_interleave_size=self.parallel_config.cp_kv_cache_interleave_size,
                use_replayssm=self.cache_config.use_replayssm or replayssm_sd_enabled(self.vllm_config),
            )
