# SPDX-License-Identifier: Apache-2.0
"""Qwen4 checkpoint compatibility for PLE buffers and optional online expert quantization."""

import torch

PLE_HASH_BUFFERS = ("layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets")


def restore_ple_hash_buffers(embedding, weights):
    """Recover exact config-derived integers only for a verified BF16 export."""
    for name, value in weights:
        if name in PLE_HASH_BUFFERS and value.dtype == torch.bfloat16:
            # neusemi exported these int64 buffers as BF16. Casting them back
            # loses the odd multipliers, per-head primes and exact offsets.
            # vLLM builds the original integers on CPU before loading shards.
            exact = getattr(embedding, name)
            if exact.dtype != torch.int64 or not torch.equal(value.cpu(), exact.to(torch.bfloat16)):
                raise ValueError(f"Qwen4 PLE {name} disagrees with the BF16 encoding of the configured hash layout")
            value = exact.clone()
        yield name, value


def quantize_rows(weight):
    """Symmetric per-output-channel weight quantization, before TP slicing."""
    if weight.device.type != "cpu" or not weight.is_floating_point() or weight.ndim != 2:
        raise ValueError("Expected floating-point CPU matrix for Qwen4 online W8A8")
    x = weight.float()
    scale = x.abs().amax(1, keepdim=True) / 127
    scale.masked_fill_(scale == 0, 1.0)
    return (x / scale).round().clamp_(-127, 127).to(torch.int8), scale, torch.zeros_like(scale)


def quantize_fused_experts(weights):
    # ModelSlim uses separate projections. Bound the conversion workspace to
    # one expert, including for the 1 GiB gate_up tensor. Each rank computes
    # exactly the same scale before the row-parallel down matrix is sharded.
    for name, tensor in weights:
        if name.startswith(("model.visual.", "mtp.")):
            continue
        if not name.endswith((".mlp.experts.gate_up_proj", ".mlp.experts.down_proj")):
            yield name, tensor
            continue
        if tensor.ndim != 3 or tensor.dtype not in (torch.float16, torch.bfloat16, torch.float32):
            raise ValueError(f"Not a Qwen4 floating point expert checkpoint at {name}")
        stem, part = name.rsplit(".", 1)
        names = ("gate_proj", "up_proj") if part == "gate_up_proj" else ("down_proj",)
        for expert_id, expert in enumerate(tensor.unbind(0)):
            for proj, matrix in zip(names, expert.chunk(len(names), 0), strict=True):
                base = f"{stem}.{expert_id}.{proj}"
                for suffix, value in zip(
                    ("weight", "weight_scale", "weight_offset"), quantize_rows(matrix), strict=True
                ):
                    yield f"{base}.{suffix}", value
