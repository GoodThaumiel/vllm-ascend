# SPDX-License-Identifier: Apache-2.0
"""Reuse the existing paged GQA owner, replace the GPU-only QSA index and mask."""

from copy import copy

import torch
from torch import nn
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.layernorm import GemmaRMSNorm
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.model_executor.models.qwen3_next import Qwen3NextAttention

from .qwen4_index import FIRST_SPARSE, GROUP, TOP, additive_mask, compress, decode_index, rotate, select_blocks


class Indexer310(nn.Module):
    def __init__(self, vllm_config, config, prefix):
        super().__init__()
        geometry = (
            config.indexer_n_heads,
            config.indexer_kv_heads,
            config.indexer_head_dim,
            config.indexer_compress_ratio,
            config.indexer_budget,
        )
        if geometry != (4, 1, 128, GROUP, TOP * GROUP):
            raise ValueError(f"Unsupported QSA geometry {geometry}")
        self.index_qk_proj = ReplicatedLinear(
            2048, 640, bias=False, quant_config=vllm_config.quant_config, prefix=f"{prefix}.index_qk_proj"
        )
        self.q_layernorm = GemmaRMSNorm(128, eps=config.rms_norm_eps)
        self.k_layernorm = GemmaRMSNorm(128, eps=config.rms_norm_eps)
        count = vllm_config.scheduler_config.max_num_seqs
        capacity = vllm_config.model_config.max_model_len
        self.sparse_enabled = capacity >= FIRST_SPARSE
        self.register_buffer("tail", torch.empty(count, 3, 128, dtype=torch.half), persistent=False)
        self.register_buffer("keys", torch.empty(count, capacity // GROUP, 128, dtype=torch.half), persistent=False)

    def forward(self, hidden, step, cache):
        if not self.sparse_enabled:
            return None
        qk, _ = self.index_qk_proj(hidden)
        if step.dummy:
            return None
        if len(step.rows) > 1 and step.rows[-1].end == len(step.rows):
            return decode_index(qk, step.rows, self.keys, self.tail, cache, self.q_layernorm, self.k_layernorm)
        selected = []
        for row in step.rows:
            q, k = qk[row.start : row.end].split((512, 128), -1)
            first = row.past // GROUP
            pooled = compress(row, k, self.tail[row.slot])
            keys = self.keys[row.slot]
            if pooled is not None:
                last = first + pooled.size(0)
                rotary = cache[first * GROUP : last * GROUP : GROUP].contiguous()
                keys[first:last].copy_(rotate(self.k_layernorm(pooled)[:, None], rotary).squeeze(1))
            length = row.past + row.end - row.start
            if length < FIRST_SPARSE:
                selected.append(None)
                continue
            start = max(FIRST_SPARSE - 1, row.past)
            q = self.q_layernorm(q[start - row.past :].reshape(-1, 128)).view(-1, 4, 128)
            q = rotate(q, cache[start:length])
            selected.append(select_blocks(q, keys[: length // GROUP], start))
        if all(indices is None for indices in selected):
            return None
        return step.rows, selected


class QSA310(Qwen3NextAttention):
    def __init__(self, vllm_config, config, layer_id, quant_config, prefix):
        config = copy(config)
        config.max_position_embeddings = min(config.max_position_embeddings, vllm_config.model_config.max_model_len)
        super().__init__(
            config,
            model_config=vllm_config.model_config,
            cache_config=vllm_config.cache_config,
            quant_config=quant_config,
            prefix=prefix,
        )
        if not self.attn_output_gate or self.head_dim != 256 or self.rotary_emb.rotary_dim != 64:
            raise ValueError("Qwen4 QSA requires the sigmoid gate and 64 rotary dimensions")
        self.indexer = Indexer310(vllm_config, config, f"{prefix}.indexer")

    def forward(self, positions, hidden_states):
        step = get_forward_context().qwen4_step
        impl = self.attn.impl
        impl.qwen4_selection = self.indexer(hidden_states, step, self.rotary_emb.cos_sin_cache)
        try:
            return super().forward(positions, hidden_states)
        finally:
            impl.qwen4_selection = None


def sparse_splitfuse(impl, query, metadata, output):
    import torch_npu

    from vllm_ascend.utils import ACL_FORMAT_FRACTAL_NZ, nd_to_nz_spec

    rows, selected = impl.qwen4_selection
    total = rows[-1].end
    lengths = [r.end - r.start for r in rows]
    table = metadata.block_tables[: len(rows)]
    width = table.size(1) * impl.key_cache.size(2)
    if any(row.past + length > width for row, length in zip(rows, lengths)) or total > query.size(0):
        raise RuntimeError("Qwen4 QSA row exceeds the bound paged KV table")
    mask = additive_mask(rows, selected, width, query.device)
    nz = torch_npu.npu_format_cast(nd_to_nz_spec(mask).contiguous(), ACL_FORMAT_FRACTAL_NZ)
    torch_npu._npu_paged_attention_splitfuse(
        query=query[:total],
        key_cache=impl.key_cache,
        value_cache=impl.value_cache,
        mask=nz,
        block_table=table,
        seq_len=torch.tensor(lengths, dtype=torch.int32, device="cpu"),
        context_lens=metadata.seq_lens[: len(rows)].to(device=query.device, dtype=torch.int32),
        num_kv_heads=impl.num_kv_heads,
        num_heads=impl.num_heads,
        scale_value=impl.scale,
        out=output[:total],
    )
    return output
