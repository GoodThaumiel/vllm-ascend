# SPDX-License-Identifier: Apache-2.0
"""Reuse the existing paged GQA owner, replace the GPU-only QSA index and mask."""

from copy import copy

import torch
from torch import nn
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.layernorm import GemmaRMSNorm
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.model_executor.models.qwen3_next import Qwen3NextAttention

from .qwen4_index import (
    FIRST_SPARSE,
    GROUP,
    TOP,
    MixedSelection,
    additive_mask,
    compress,
    decode_index,
    decode_metadata,
    graph_index,
    graph_mask,
    pack_decode,
    rotate,
    select_blocks,
    sparse_nz,
    window_index,
)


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
        graph = not vllm_config.model_config.enforce_eager
        # One spare *quartet* per lane rather than a second full KV history.
        stride = max(1, capacity // GROUP)
        groups = (vllm_config.num_speculative_tokens + 4) // 4 if vllm_config.speculative_config else 1
        scratch = (count * groups + stride - 1) // stride if graph else 0
        self.sparse_enabled = capacity >= FIRST_SPARSE
        if vllm_config.speculative_config is not None:
            self.register_buffer(
                "rollback",
                torch.zeros(
                    2 * count if graph else count, 3 + vllm_config.num_speculative_tokens + 1, 128, dtype=torch.half
                ),
                persistent=False,
            )
        self.register_buffer(
            "tail", torch.zeros(2 * count if graph else count, 3, 128, dtype=torch.half), persistent=False
        )
        self.register_buffer(
            "keys", torch.zeros(count + scratch, capacity // GROUP, 128, dtype=torch.half), persistent=False
        )

    def forward(self, hidden, step, cache):
        if not self.sparse_enabled:
            return None
        qk, _ = self.index_qk_proj(hidden)
        graph = getattr(get_forward_context(), "qwen4_decode", None)
        if graph is not None:
            if hasattr(self, "rollback"):
                return window_index(
                    qk, graph, self.keys, self.tail, cache, self.q_layernorm, self.k_layernorm, rollback=self.rollback
                )
            return graph_index(qk, graph, self.keys, self.tail, cache, self.q_layernorm, self.k_layernorm)
        if step.dummy:
            return None
        return self.select(qk, step.rows, cache, batch_prefix=not hasattr(self, "rollback"))

    def select(self, qk, rows, cache, *, batch_prefix=True):
        # MRv1 normally orders decode rows first. Only batch the contiguous
        # prefix. A singleton elsewhere remains on the original chunk path.
        n = next((i for i, r in enumerate(rows) if r.end != i + 1), len(rows)) if batch_prefix else 0
        packed = None
        if n > 1:
            packed = decode_index(qk, rows[:n], self.keys, self.tail, cache, self.q_layernorm, self.k_layernorm)
            if n == len(rows):
                return packed
        else:
            n = 0
        selected = []
        for row in rows[n:]:
            q, k = qk[row.start : row.end].split((512, 128), -1)
            first = row.past // GROUP
            if row.drafts or row.previous_start is not None:
                from .qwen4_state import stage_quartet

                stage_quartet(row, k, self.tail[row.slot], self.rollback[row.slot])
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
        if packed is None and all(indices is None for indices in selected):
            return None
        if n:
            return rows, MixedSelection(n, None if packed is None else packed[1], selected)
        return rows, selected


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


class DraftQSA310(QSA310):
    """MTP has its own QSA weights, keys and mutable quartet tail."""

    def __init__(self, vllm_config, *args, **kwargs):
        super().__init__(vllm_config, *args, **kwargs)
        # MTP may overwrite rejected rows in its very next substep. Keep
        # raw keys request-local so we can restart at any accepted offset.
        self.register_buffer(
            "raw",
            self.indexer.tail.new_empty(
                vllm_config.scheduler_config.max_num_seqs * (1 if vllm_config.model_config.enforce_eager else 2),
                vllm_config.model_config.max_model_len,
                128,
            ),
            persistent=False,
        )

    def forward(self, positions, hidden_states):
        from .qwen4_state import Row
        from .rotary_embedding import set_mrope_apply_rotary_slices

        # Text-only MTP shifts positions at every substep. Never reuse target slices.
        set_mrope_apply_rotary_slices(self.rotary_emb.cos_sin_cache, positions[0] if positions.ndim == 2 else positions)
        ctx = get_forward_context()
        step = getattr(ctx, "qwen4_draft_step", None)
        selection = None
        first = step is not None and ctx.qwen4_first_pass
        if first:
            ctx.qwen4_first_pass = False
        graphs = getattr(ctx, "qwen4_draft_graphs", None)
        if graphs is not None and self.indexer.sparse_enabled:
            graph = next(graphs)
            ctx.qwen4_decode = graph
            idx = self.indexer
            qk, _ = idx.index_qk_proj(hidden_states[: graph.width * ctx.qwen4_draft_rows])
            selection = window_index(
                qk,
                graph,
                idx.keys,
                idx.tail,
                self.rotary_emb.cos_sin_cache,
                idx.q_layernorm,
                idx.k_layernorm,
                raw=self.raw,
            )
        elif step is not None and self.indexer.sparse_enabled:
            rows = step.rows
            if not first:
                pos = positions[0] if positions.ndim == 2 else positions
                starts = pos[: len(rows)].cpu().tolist()
                rows = [Row(i, i + 1, past, r.slot) for i, (r, past) in enumerate(zip(rows, starts, strict=True))]
            qk, _ = self.indexer.index_qk_proj(hidden_states)
            if rows[-1].end > len(qk):
                raise RuntimeError("MTP padded draft batch is shorter than the target")
            clean = []
            for row in rows:
                raw = self.raw[row.slot]
                rem = row.past % GROUP
                if rem:
                    self.indexer.tail[row.slot, :rem].copy_(raw[row.past - rem : row.past])
                raw[row.past : row.past + row.end - row.start].copy_(qk[row.start : row.end, 512:])
                clean.append(Row(row.start, row.end, row.past, row.slot))
            selection = self.indexer.select(qk, clean, self.rotary_emb.cos_sin_cache, batch_prefix=False)
        impl = self.attn.impl
        impl.qwen4_selection = selection
        try:
            out = Qwen3NextAttention.forward(self, positions, hidden_states)
            if first:
                step.prefix.publish(step)
            return out
        finally:
            impl.qwen4_selection = None


def _direct_decode(query, selected, graph, table, impl, output, *, mixed_lengths=False):
    n = selected[0].size(0)
    if not (
        hasattr(torch.ops.qwen4_310p, "direct")
        and query.dtype == torch.float16
        and impl.scale == 1 / 16
        and query[:n].numel() == n * 2048
        and 0 < table.size(1) < 256
    ):
        return False
    ids, meta = decode_metadata(selected, table, graph, mixed_lengths=mixed_lengths)
    y = torch.ops.qwen4_310p.direct(query[:n].contiguous().view(n, 2048), impl.key_cache, impl.value_cache, ids, meta)
    output[:n].copy_(y.view_as(output[:n]))
    return True


def sparse_splitfuse(impl, query, metadata, output, *, compact=True):
    import torch_npu

    from vllm_ascend.utils import ACL_FORMAT_FRACTAL_NZ, nd_to_nz_spec

    graph = (
        getattr(get_forward_context(), "qwen4_decode", None) if isinstance(impl.qwen4_selection, torch.Tensor) else None
    )
    mixed_lengths = False
    if graph is not None:
        total = impl.qwen4_selection.size(0)
        if hasattr(graph, "width"):
            b = total // graph.width
            table = metadata.block_tables[:b]
            width = table.size(1) * impl.key_cache.size(2)
            padded = (total + 15) // 16 * 16
            nz = torch_npu.empty_with_format(
                size=(1, width // 16, padded, 16),
                dtype=query.dtype,
                device=query.device,
                acl_format=ACL_FORMAT_FRACTAL_NZ,
            )
            torch.ops.qwen4_310p.sparse_mask(impl.qwen4_selection.int().contiguous(), graph.layout[:padded], nz)
            torch_npu._npu_paged_attention_splitfuse(
                query=query[:total],
                key_cache=impl.key_cache,
                value_cache=impl.value_cache,
                block_table=table,
                context_lens=graph.lengths[:b],
                seq_len=graph.query_lens[:b],
                mask=nz,
                num_heads=impl.num_heads,
                num_kv_heads=impl.num_kv_heads,
                scale_value=impl.scale,
                out=output[:total],
            )
            return output
        table = metadata.block_tables[:total]
        selected = (impl.qwen4_selection, graph.lengths[:total])
        eligible = table.size(1) < 256
    else:
        rows, selected = impl.qwen4_selection
        total = rows[-1].end
        lengths = [r.end - r.start for r in rows]
        table = metadata.block_tables[: len(rows)]
        width = table.size(1) * impl.key_cache.size(2)
        if any(row.past + length > width for row, length in zip(rows, lengths)) or total > query.size(0):
            raise RuntimeError("Qwen4 QSA row exceeds the bound paged KV table")
        eligible = isinstance(selected, tuple) and total == len(rows) and table.size(1) < 256
        mixed_lengths = eligible and min(r.past for r in rows) < FIRST_SPARSE - 1
    if (
        compact
        and eligible
        and 8 <= total <= 64
        and impl.num_heads == 8
        and impl.num_kv_heads == 1
        and impl.key_cache.shape[1:] == (16, 64, 16)
        and impl.key_cache.dtype == torch.float16
        and table.dtype == torch.int32
        and impl.key_cache.is_contiguous()
        and impl.value_cache.is_contiguous()
        and impl.key_cache.shape == impl.value_cache.shape
        and torch_npu.get_npu_format(impl.key_cache) == ACL_FORMAT_FRACTAL_NZ
        and torch_npu.get_npu_format(impl.value_cache) == ACL_FORMAT_FRACTAL_NZ
        and hasattr(torch.ops.qwen4_310p, "pack_pages")
    ):
        if _direct_decode(query, selected, graph, table, impl, output, mixed_lengths=mixed_lengths):
            return output
        # The old eager compact path assumes every lane has 512 valid
        # groups. Without direct(), mixed lengths still need SplitFuse.
        if not mixed_lengths:
            args = (selected, table, impl.key_cache, impl.value_cache)
            k, v, page_ids, lengths_npu = pack_decode(*args, graph=graph) if graph is not None else pack_decode(*args)
            torch_npu._npu_paged_attention(
                query=query[:total],
                key_cache=k,
                value_cache=v,
                block_table=page_ids,
                context_lens=lengths_npu,
                num_heads=impl.num_heads,
                num_kv_heads=1,
                scale_value=impl.scale,
                out=output[:total],
            )
            return output
    if graph is not None:
        n = total
        width = table.size(1) * impl.key_cache.size(2)
        mask = graph_mask(impl.qwen4_selection, graph.invalid[:n], width, graph.mask_offsets[:n])
        nd = nd_to_nz_spec(mask).contiguous()
        nz = torch_npu.empty_with_format(
            size=nd.shape, dtype=nd.dtype, device=query.device, acl_format=ACL_FORMAT_FRACTAL_NZ
        )
        # nd_to_nz_spec already tiled the logical mask. Last two dimensions
        # [16*m, 16] mean no further permutation or physical padding in NZ.
        # CANN 9.2.1 dispatches non-capturable Identity for cast and copy_.
        import acl

        size = nd.numel() * nd.element_size()
        stream = torch.npu.current_stream(query.device).npu_stream
        rc = acl.rt.memcpy_async(nz.data_ptr(), size, nd.data_ptr(), size, 3, stream)
        if rc:
            raise RuntimeError(f"QSA device mask copy failed ({rc})")
        torch_npu._npu_paged_attention_splitfuse(
            query=query[:n],
            key_cache=impl.key_cache,
            value_cache=impl.value_cache,
            block_table=table,
            context_lens=metadata.seq_lens[:n],
            seq_len=graph.ones[:n],
            mask=nz,
            num_heads=impl.num_heads,
            num_kv_heads=impl.num_kv_heads,
            scale_value=impl.scale,
            out=output[:n],
        )
        return output
    nz = sparse_nz(rows, selected, width, query.device)
    if nz is None:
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
