# SPDX-License-Identifier: Apache-2.0
"""Text-only Engram on 310P. Only the requested embedding rows travel to HBM."""

import math
from dataclasses import replace

import torch
from torch import nn
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_reduce,
)
from vllm.forward_context import get_forward_context
from vllm.models.qwen4_exp.amd import ple_layer
from vllm.models.qwen4_exp.common.ple import copy_ple_embedding_shard_
from vllm.v1.attention.backend import AttentionCGSupport, AttentionMetadataBuilder

from .qwen4_hc import grouped_norm
from .qwen4_state import ngram_ids
from .qwen4_weights import restore_ple_hash_buffers


class HostTable(nn.Module):
    """Contiguous vocabulary shards, independent of the checkpoint file boundaries."""

    def __init__(self, num_embeddings, embedding_dim, *, padding_size, prefix):
        super().__init__()
        tp = get_tensor_model_parallel_world_size()
        if num_embeddings % tp:
            raise ValueError("Qwen4 PLE vocabulary must be divisible by TP")
        self.org_vocab_size = num_embeddings
        self.embedding_dim = embedding_dim
        rows = num_embeddings // tp
        self.start = get_tensor_model_parallel_rank() * rows
        self.end = self.start + rows
        self.weight = nn.Parameter(torch.empty(rows, embedding_dim, dtype=torch.float16, device="cpu"), False)
        self.weight.weight_loader = self.weight_loader

    def weight_loader(self, param, weight, *, checkpoint_start=0):
        copy_ple_embedding_shard_(
            param.data, weight, checkpoint_start=checkpoint_start, tp_start=self.start, tp_end=self.end
        )

    def lookup_cpu(self, indices):
        indices = indices.flatten()
        valid = (indices >= self.start) & (indices < self.end)
        local = (indices - self.start).masked_fill_(~valid, 0)
        data = self.weight.index_select(0, local).masked_fill_(~valid[:, None], 0)
        return data

    def forward(self, indices, device):
        return tensor_model_parallel_all_reduce(self.lookup_cpu(indices).to(device))


class NGramEmbedding310(ple_layer.Qwen4ExpNGramEmbedding):
    def __init__(self, *args, **kwargs):
        # Retain 0.30's hash constants and 128-way checkpoint loader.
        with torch.device("cpu"):
            super().__init__(*args, **kwargs)
        if self.ngram_size != 3 or self.heads_per_ngram != 8:
            raise ValueError("Only Qwen4 2/3-gram with eight heads per order is supported")

    def load_weights(self, weights):
        return super().load_weights(restore_ple_hash_buffers(self, weights))

    def lookup_cpu(self, step):
        indices = ngram_ids(
            step, self.eos_token_id, self.layer_multipliers, self.ngram_heads_vocab_sizes, self.ngram_heads_offsets
        )
        return self.ngram_embedding.lookup_cpu(indices).view(-1, self.embedding_dim)

    def forward(self, input_ids, query_start_loc, ngram_context):
        local = self.lookup_cpu(get_forward_context().qwen4_step)
        result = tensor_model_parallel_all_reduce(local.to(input_ids.device))
        if input_ids.numel() > result.size(0):
            result = torch.nn.functional.pad(result, (0, 0, 0, input_ids.numel() - result.size(0)))
        return result


def _use_ple_gate(q):
    return q.device.type == "npu" and q.size(0) > 64 and hasattr(torch.ops.qwen4_310p, "ple_gate")


class PLEBuilder310(AttentionMetadataBuilder):
    # The runner stages short-conv slots from the same MRv1 block table
    # used by Mamba copy-on-write, without the GPU speculative metadata.
    _cudagraph_support = AttentionCGSupport.UNIFORM_BATCH
    reorder_batch_threshold = 1

    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)

    def build(self, common_prefix_len, common_attn_metadata, fast_build=False, **kwargs):
        return common_attn_metadata


class PLEBackend310(ple_layer.PleShortConvAttentionBackend):
    @staticmethod
    def get_builder_cls():
        return PLEBuilder310


class PLE310(ple_layer.Qwen4ExpPLELayer):
    def __init__(self, config, vllm_config, **kwargs):
        super().__init__(config, vllm_config, **kwargs)
        self.paged = vllm_config.cache_config.enable_prefix_caching
        if not self.paged:
            del vllm_config.compilation_config.static_forward_context[self.prefix]
        if self.conv_state_len != 9 or self.conv_kernel_size != 4:
            raise ValueError("Unsupported PLE convolution geometry")
        self.register_buffer(
            "history",
            torch.zeros(
                1
                if self.paged
                else vllm_config.scheduler_config.max_num_seqs * (1 if vllm_config.model_config.enforce_eager else 2),
                9,
                self.hc_hidden_size,
                dtype=torch.float16,
            ),
            persistent=False,
        )

    def get_kv_cache_spec(self, vllm_config):
        # Candidates fit in the convolution time axis, never in extra pages.
        return replace(super().get_kv_cache_spec(vllm_config), num_speculative_blocks=0)

    def get_attn_backend(self):
        return PLEBackend310

    def forward(self, hidden_states, input_ids, query_start_loc, ngram_context):
        step = get_forward_context().qwen4_step
        graph = getattr(get_forward_context(), "qwen4_decode", None)
        embedded = (
            self.ple_embedding(input_ids, query_start_loc, ngram_context)
            if graph is None
            else tensor_model_parallel_all_reduce(graph.embeddings[self.ple_embedding][: hidden_states.size(0)])
        )
        gated, normalized, taps = self.project_gate(hidden_states, embedded)
        return self.convolve(gated, normalized, taps, step, graph)

    def project_gate(self, hidden_states, embedded):
        key, _ = self.key_proj(embedded)
        value, _ = self.value_proj(embedded)
        q = grouped_norm(self.norm_query, hidden_states)
        k = grouped_norm(self.norm_key, key)
        fast = _use_ple_gate(q)
        product = torch.ops.qwen4_310p.product(k, q) if fast else k.float() * q.float()
        dot = product.view(-1, 4, 2048).sum(-1, keepdim=True) / math.sqrt(2048)
        del product
        gate = torch.sigmoid(dot.sign() * dot.abs().clamp_min(1e-6).sqrt())
        if fast:
            factors = gate.view(-1, 4)
            gated = torch.ops.qwen4_310p.ple_gate(value.contiguous(), torch.cat((factors, factors), dim=1))
        else:
            gated = (gate * value.float().unsqueeze(1)).flatten(1).half()
        normalized = grouped_norm(self.norm_conv, gated)
        taps = self.conv1d.weight.view(8192, 4).t().contiguous()
        return gated, normalized, taps

    def convolve(self, gated, normalized, taps, step, graph):
        paged = self.paged and (not step.dummy or graph is not None)
        bank = self.kv_cache[0] if paged else self.history
        out = torch.empty_like(normalized)
        count = len(step.rows) if graph is None else normalized.size(0)
        if graph is not None and self.num_spec_tokens:
            b = count // graph.width
            previous = bank.flatten(0, 1).index_select(0, graph.history[: b * 9]).view(b, 9, -1)
            windows = torch.cat((previous, normalized.view(b, graph.width, -1)), dim=1)
            bank.index_copy_(0, graph.ple_slots[:b], windows[:, 1:].contiguous())
            inputs = windows.flatten(0, 1).index_select(0, graph.windows[: 10 * count])
            return gated + torch.ops.qwen4_310p.ple_conv(inputs, taps, True)
        if graph is not None or (
            not self.num_spec_tokens and count > 1 and count == step.rows[-1].end and all(r.past for r in step.rows)
        ):
            slots = (
                (graph.ple_slots[:count] if paged else graph.lanes(count)[0])
                if graph is not None
                else torch.tensor(
                    [r.ple_slot if paged else r.slot for r in step.rows], dtype=torch.long, device="cpu"
                ).to(out.device)
            )
            previous = bank.index_select(0, slots)
            windows = torch.cat((previous, normalized[:count, None]), dim=1)
            out[:count] = torch.ops.qwen4_310p.ple_conv(windows.flatten(0, 1), taps, True)
            bank.index_copy_(0, slots, windows[:, 1:].contiguous())
            out[count:].zero_()
            return gated + out
        for row in step.rows:
            history = bank[row.ple_slot if paged else row.slot]
            # Mamba align may have copied a shifted window to a new page.
            # Its accepted count is reset to one in that case.
            offset = row.history_offset
            previous = history[offset : offset + 9] if row.past else torch.zeros_like(history[:9])
            inputs = torch.cat((previous, normalized[row.start : row.end]))
            out[row.start : row.end] = torch.ops.qwen4_310p.ple_conv(inputs, taps)
            if not step.dummy:
                # Store every candidate window overlapping the same nine taps.
                width = 9 + row.drafts
                history[:width].copy_(inputs[-width:])
        out[step.rows[-1].end :].zero_()
        return gated + out
