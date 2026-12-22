#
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
# This file is a part of the vllm-ascend project.
#

from typing import Any

import torch
from vllm.v1.attention.backends.utils import CommonAttentionMetadata
from vllm.v1.sample.metadata import SamplingMetadata

from vllm_ascend._310p.ops.rotary_embedding import AscendRotaryEmbedding310
from vllm_ascend.spec_decode.llm_base_proposer import AscendSpecDecodeBaseProposer

_original_run_merged_draft = AscendSpecDecodeBaseProposer._run_merged_draft


class AscendSpecDecodeBaseProposer310(AscendSpecDecodeBaseProposer):
    """310P proposer overrides for NPU-specific spec-decode workarounds."""

    def _run_merged_draft(
        self,
        num_input_tokens,
        batch_size,
        token_indices_to_sample,
        target_positions,
        inputs_embeds,
        multi_steps_attn_metadata,
        num_tokens,
        is_prefill=None,
        sampling_metadata: SamplingMetadata | None = None,
    ) -> torch.Tensor:
        step = getattr(self.runner, "_q4_draft_step", None)
        if getattr(self.runner, "_q4_slots", None) is not None:
            from vllm.forward_context import get_forward_context

            ctx = get_forward_context()
            ctx.skip_compiled = True
            ctx.qwen4_draft_step = step
            if self.runner._q4_uniform_dummy and self.use_cuda_graph:
                ctx.qwen4_draft_graphs = iter(self.runner._q4_windows)
                ctx.qwen4_draft_rows = num_input_tokens // (self.num_speculative_tokens + 1)
            ctx.qwen4_first_pass = True
            self.runner._q4_draft_step = None
        AscendRotaryEmbedding310.set_rope_position_flag_310p(True)
        try:
            result = _original_run_merged_draft(
                self,
                num_input_tokens,
                batch_size,
                token_indices_to_sample,
                target_positions,
                inputs_embeds,
                multi_steps_attn_metadata,
                num_tokens,
                is_prefill,
                sampling_metadata,
            )
        finally:
            if step is not None:
                ctx.qwen4_draft_step = None
            AscendRotaryEmbedding310.set_rope_position_flag_310p(False)
        return result

    def set_inputs_first_pass(
        self,
        target_token_ids: torch.Tensor,
        next_token_ids: torch.Tensor,
        target_positions: torch.Tensor,
        target_hidden_states: torch.Tensor,
        token_indices_to_sample: torch.Tensor | None,
        cad: CommonAttentionMetadata,
        num_rejected_tokens_gpu: torch.Tensor | None,
        req_scheduled_tokens=None,
        long_seq_metadata=None,
        num_prefill_reqs=0,
        num_decode_reqs=0,
    ) -> tuple[int, torch.Tensor, CommonAttentionMetadata, tuple[Any, Any] | None]:
        if not self.needs_extra_input_slots:
            # 310P workaround for MTP:
            # The NPU implementation of the slice assign
            #   self.input_ids[:num_tokens-1] = target_token_ids[1:]
            # can corrupt the tail element (index num_tokens-1) of the
            # persistent drafter input_ids buffer. We save/restore it to
            # avoid feeding garbage to the draft model or later GatherV2.
            if token_indices_to_sample is None:
                token_indices_to_sample = cad.query_start_loc[1:] - 1

            num_tokens = target_token_ids.shape[0]

            # Protected shift (310P specific)
            tail_save = self.input_ids[num_tokens - 1].clone()
            self.input_ids[: num_tokens - 1] = target_token_ids[1:]
            self.input_ids[num_tokens - 1] = tail_save

            # Replace the last token with the next token.
            step = getattr(self.runner, "_q4_draft_step", None)
            if step is not None:
                # Intermediate prompt chunks have no sampled bonus. Their
                # next input is known and participates in the draft page key.
                batch = self.runner.input_batch
                lookahead = [
                    (i, int(batch.token_ids_cpu[i, end]))
                    for i, row in enumerate(step.rows)
                    if (end := row.past + row.end - row.start) < batch.num_prompt_tokens[i]
                ]
                if lookahead:
                    next_token_ids = next_token_ids.clone()
                    for i, token in lookahead:
                        next_token_ids[i] = token
            self.input_ids[token_indices_to_sample] = next_token_ids
            if step is not None and self.use_cuda_graph and self.runner._q4_decode_active:
                from dataclasses import replace

                from vllm_ascend._310p.ops.qwen4_state import Row

                # This synchronization stays outside capture. Later substeps
                # restart after the accepted prefix, not after all K proposals.
                windows = self.runner._q4_windows
                windows[0].stage(step, num_tokens)
                if len(windows) > 1:
                    indices = token_indices_to_sample.cpu().tolist()
                    for j, window in enumerate(windows[1:], 1):
                        rows = []
                        for i, (row, index) in enumerate(zip(step.rows, indices, strict=True)):
                            if not row.start <= index < row.end:
                                raise ValueError("Qwen4 MTP sampling index outside target row")
                            pos = row.past + index - row.start + j
                            rows.append(Row(i, i + 1, pos if pos < window.limit else 0, row.slot))
                        window.stage(replace(step, rows=tuple(rows)), len(rows))
                self.runner._q4_draft_step = None

            assert self.runner is not None

            # 310P does not support DCP, so skip context-parallel handling.
            ori_token_indices_to_sample = None
            query_lens_d = None

            self._set_positions(num_tokens, target_positions)
            self.hidden_states[:num_tokens] = target_hidden_states.view(num_tokens, -1)

            return num_tokens, token_indices_to_sample, cad, (query_lens_d, ori_token_indices_to_sample)
        return super().set_inputs_first_pass(
            target_token_ids,
            next_token_ids,
            target_positions,
            target_hidden_states,
            token_indices_to_sample,
            cad,
            num_rejected_tokens_gpu,
            req_scheduled_tokens=req_scheduled_tokens,
            long_seq_metadata=long_seq_metadata,
            num_prefill_reqs=num_prefill_reqs,
            num_decode_reqs=num_decode_reqs,
        )
