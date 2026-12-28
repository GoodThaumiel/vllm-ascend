#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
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
#
import torch
import torch_npu
from vllm.forward_context import get_forward_context, is_forward_context_available

from vllm_ascend._310p.ops.prefill_gmm import supports_device, target_full_decode_b64
from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.ops.fused_moe.router.grouped_topk_router import AscendGroupedTopKRouter


def _has_target_prefill() -> bool:
    if not is_forward_context_available():
        return False
    context = get_forward_context()
    metadata = context.attn_metadata
    return (
        not getattr(context, "is_draft_model", False)
        and isinstance(metadata, dict)
        and any(getattr(layer_metadata, "num_prefills", 0) > 0 for layer_metadata in metadata.values())
    )


class AscendGroupedTopKRouter310(AscendGroupedTopKRouter):
    """310P router with chunked softmax top-k routing."""

    MAX_TOKENS_PER_GATING_CALL = 1024
    SELECTED_SOFTMAX_GEOMETRY = (256, 8)

    def _compute_routing(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        indices_type: torch.dtype | None,
        *,
        input_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.scoring_func != "softmax" or self.use_grouped_topk or self.e_score_correction_bias is not None:
            return super()._compute_routing(
                hidden_states=hidden_states,
                router_logits=router_logits,
                indices_type=indices_type,
                input_ids=input_ids,
            )

        # Fallback gate paths may still produce FP32 logits.
        # npu_moe_gating_top_k_softmax requires FP16 ND input. This adjusts
        # dtype only; the default FP16 gate path needs no dtype conversion.
        router_logits = router_logits.to(torch.float16)

        supports_softmax_topk = (
            self.renormalize
            and router_logits.ndim == 2
            and (router_logits.shape[-1], self.top_k) == self.SELECTED_SOFTMAX_GEOMETRY
        )
        if (
            supports_softmax_topk
            and target_full_decode_b64(
                router_logits.shape[0], enabled=get_ascend_config().decode_probe_moe_router
            )
            and supports_device(router_logits.device)
        ):
            # The native router ranks FP16 probabilities. Ranking logits first
            # can select different experts after the probabilities round to ties.
            weights, ids = router_logits.softmax(dim=-1).topk(self.top_k, dim=-1)
            weights = self._renormalize_topk_weights(weights)
            return weights * self.routed_scaling_factor, ids.to(torch.int32)

        if supports_softmax_topk and _has_target_prefill():
            weights = []
            expert_ids = []
            for chunk in router_logits.split(self.MAX_TOKENS_PER_GATING_CALL, dim=0):
                selected_logits, ids = chunk.topk(self.top_k, dim=-1)
                weights.append(selected_logits.float().softmax(dim=-1).to(chunk.dtype))
                expert_ids.append(ids.to(torch.int32))
            topk_weights = weights[0] if len(weights) == 1 else torch.cat(weights, dim=0)
            topk_ids = expert_ids[0] if len(expert_ids) == 1 else torch.cat(expert_ids, dim=0)
            return topk_weights * self.routed_scaling_factor, topk_ids

        if router_logits.shape[0] > self.MAX_TOKENS_PER_GATING_CALL:
            topk_results = [
                torch_npu.npu_moe_gating_top_k_softmax(router_logits_chunk, k=self.top_k)
                for router_logits_chunk in router_logits.split(self.MAX_TOKENS_PER_GATING_CALL, dim=0)
            ]
            topk_weights = torch.cat([result[0] for result in topk_results], dim=0)
            topk_ids = torch.cat([result[1] for result in topk_results], dim=0)
        else:
            topk_weights, topk_ids, _ = torch_npu.npu_moe_gating_top_k_softmax(router_logits, k=self.top_k)

        topk_weights = self._renormalize_topk_weights(topk_weights)
        topk_weights = topk_weights * self.routed_scaling_factor
        return topk_weights, topk_ids.to(torch.int32)
