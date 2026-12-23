# SPDX-License-Identifier: Apache-2.0
"""Opt-in, single-request Qwen4 DFlash2 audit. Never log prompts or token IDs."""

import json
import logging
import math
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F

logger = logging.getLogger("vllm")


def _emit(**values):
    logger.info("Q4_DFLASH_AUDIT %s", json.dumps(values, allow_nan=False))


def _error(actual, expected):
    diff = actual.float() - expected.float()
    if not torch.isfinite(diff).all():
        return None
    rel = diff.norm() / expected.float().norm().clamp_min(1e-12)
    return round(float(rel), 6) if torch.isfinite(rel) else None


def _norm(x, weight):
    return F.rms_norm(x, (x.shape[-1],), weight, eps=1e-6)


def _conv(x, delta, kernel):
    # One request, two causal taps, no wrap from the previous request.
    coeff = kernel + delta.repeat_interleave(x.shape[-1] // delta.shape[-1], -1)
    return x * coeff[:, 0] + F.pad(x[:-1], (0, 0, 1, 0)) * coeff[:, 1]


def _rotate(x, positions):
    half = x.shape[-1] // 2
    angles = positions.float()[:, None, None] * (1e7 ** (-torch.arange(half, device="cpu").float() / half))
    a, b = x.chunk(2, -1)
    return torch.cat((a * angles.cos() - b * angles.sin(), b * angles.cos() + a * angles.sin()), -1)


def dense_draft(weight, context, embeds, *, depth, head_dim, causal):
    """Independent, unsharded FP32 reference on CPU for short, uncached B1.

    Context rows are accepted target HC features. Queries are bonus + masks.
    No device KV cache, packed weights, SplitFuse, TP collectives or graph.
    """
    projected = F.linear(context, weight("fc.weight"))
    ctx = _norm(projected, weight("hidden_norm.weight"))
    n = len(ctx)
    pos = torch.arange(n + len(embeds), device="cpu")
    stages = {"embedding": embeds, "context_fc": projected, "context_norm": ctx}
    x = embeds
    for i in range(depth):
        prefix = f"layers.{i}."

        def w(name, prefix=prefix):
            return weight(prefix + name + ".weight")

        for side in ("attention", "mlp"):
            z = _norm(x, w("input_layernorm" if side == "attention" else "post_attention_layernorm"))
            stages[f"{i}.{side}_norm"] = z
            delta = F.linear(z, w(side + "_conv.kernel_projection")).view(len(z), 2, 2, -1)
            kernel = weight(prefix + side + "_conv.base_kernel")
            z = _conv(z, delta[:, 0], kernel[0])
            if side == "attention":
                stages[f"{i}.conv"] = z
                q = F.linear(z, w("self_attn.q_proj")).view(len(z), -1, head_dim)
                kv_in = torch.cat((ctx, z))
                k = F.linear(kv_in, w("self_attn.k_proj")).view(len(pos), -1, head_dim)
                v = F.linear(kv_in, w("self_attn.v_proj")).view_as(k)
                q = _rotate(_norm(q, w("self_attn.q_norm")), pos[n:])
                k = _rotate(_norm(k, w("self_attn.k_norm")), pos)
                repeat = q.shape[1] // k.shape[1]
                scores = torch.einsum("thd,shd->ths", q, k.repeat_interleave(repeat, 1)) * head_dim**-0.5
                if causal:
                    scores.masked_fill_(pos > pos[n:, None, None], -torch.inf)
                attn = torch.einsum("ths,shd->thd", scores.softmax(-1), v.repeat_interleave(repeat, 1))
                z = F.linear(attn.flatten(1), w("self_attn.o_proj"))
            else:
                act = F.silu(F.linear(z, w("mlp.gate_proj"))) * F.linear(z, w("mlp.up_proj"))
                z = F.linear(act, w("mlp.down_proj"))
            stages[f"{i}.{side}"] = z
            update = _conv(z, delta[:, 1], kernel[1])
            stages[f"{i}.{side}_out"] = update
            x = x + update
            stages[f"{i}.{side}_sum"] = x
    stages["hidden"] = _norm(x, weight("norm.weight"))
    return stages


def _project_first(head, vectors):
    # Limit transient FP32 storage when reading the 248320 x 2048 head.
    chunks = []
    for start in range(0, head.shape[0], 4096):
        chunks.append(F.linear(vectors, head[start : start + 4096].float()))
    return torch.cat(chunks, dim=-1)


def _check_reference(target_dir, draft_dir, context, query, snapshots, start=0):
    from safetensors import safe_open

    index = json.loads((target_dir / "quant_model_weights.safetensors.index.json").read_text())["weight_map"]
    embed = "model.language_model.embed_tokens.weight"
    with safe_open(str(target_dir / index[embed]), framework="pt", device="cpu") as file:
        embeds = file.get_tensor(embed).index_select(0, query.long()).float()
    # Use checkpoint metadata, independent of converted vLLM options.
    config = json.loads((draft_dir / "config.json").read_text())
    layer = config.get("transformer_layer_config", config)
    with safe_open(str(draft_dir / "model.safetensors"), framework="pt", device="cpu") as file:

        def weight(name):
            return file.get_tensor(name).float()

        stages = dense_draft(
            weight,
            context,
            embeds,
            depth=layer["num_hidden_layers"],
            head_dim=layer["head_dim"],
            causal=config.get("is_causal", not config.get("sliding_window_non_causal", False)),
        )
        for key in ("context_fc", "context_norm"):
            stages[key] = stages[key][start : start + len(snapshots[key])]
        # Check the selector on the actual first-lane candidates, holding the backbone fixed.
        code = "candidate_selector."
        ids = snapshots["ids"][0].long()
        pred = file.get_tensor(code + "predecessor_codebook")[query[0]].float()
        succ = file.get_tensor(code + "successor_codebook")[ids].float()
        h = F.linear(snapshots["hidden"][1].float(), weight(code + "hidden_projection.weight"))
        edge = snapshots["unary"][0].float() + succ @ (h * pred)

    vectors = torch.stack((snapshots["hidden"][1].float(), stages["hidden"][1]))
    with safe_open(str(target_dir / index["lm_head.weight"]), framework="pt", device="cpu") as file:
        logits = _project_first(file.get_tensor("lm_head.weight"), vectors)
    tops = logits.topk(len(ids), dim=-1).indices
    # Only report the range near the FP16 boundary. Include the CPU peak
    # even if the device has already saturated or returned NaN.
    peaks = {}
    for key, ref in stages.items():
        observed = snapshots[key].float().abs().max().item()
        expected = ref.abs().max().item()
        if not (observed < 32000 and expected < 32000):
            peaks[key] = [round(v, 3) if math.isfinite(v) else None for v in (observed, expected)]
    return {
        "peak_device_cpu": peaks,
        "stage_rel_l2": {name: _error(snapshots[name], value) for name, value in stages.items()},
        "head_rel_l2": _error(snapshots["unary"][0], logits[0, ids]),
        "edge_rel_l2": _error(snapshots["edge"], edge),
        "head_topk_overlap": int(torch.isin(tops[0], ids).sum()),
        "dense_topk_overlap": int(torch.isin(tops[1], ids).sum()),
        "dense_top1_same": bool(ids[0] == tops[1, 0]),
    }


def check_pages(proposer, pos, positions, device_prepare):
    # Compare actual SplitFuse inputs with the scheduler's *uncompacted*
    # page table, independent of the graph page compactor and slot kernel.
    metadata = proposer._buffers(1)[0][0]
    group = proposer._groups[0]
    pages = proposer._host_tables(1)[0][0].long()
    size = group.page_size
    start = max(0, int(pos[0]) - group.window + 1) // size
    stop = int(pos[-1]) // size + 1
    attn = metadata.dflash_splitfuse
    actual = attn.block_tables[0].cpu()
    context = proposer._full_inputs(1).context if device_prepare else proposer._context_out
    context = context[0, :, : len(positions)].cpu()

    def slots(indices):
        page = pages[indices.long() // size]
        return torch.where(page >= group.null_pages, page * size + indices % size, -1)

    live = positions < pos[0]
    return dict(
        kv_table_ok=torch.equal(actual[: stop - start], pages[start:stop]),
        kv_len_ok=int(attn.seq_lens[0].cpu()) == int(pos[-1]) + 1 - start * size,
        query_slots_ok=torch.equal(metadata.slot_mapping.cpu(), slots(pos)),
        context_slots_ok=torch.equal(context[1, live], slots(positions[live])),
        context_positions_ok=torch.equal(context[0, live], positions[live]),
        rejected_masked=bool((context[1, ~live] == -1).all()),
    )


def check_verify(snapshot, verify_inputs, drafts, target, sampled):
    """Only the first lane always has the same history as the target."""
    k = len(drafts)
    selected = snapshot["selected"]
    candidates = snapshot["ids"]
    first = target[0]
    mismatch = (drafts != target[:k]).nonzero()
    accepted = int(mismatch[0, 0]) if len(mismatch) else k
    valid = sampled[sampled >= 0]
    return {
        "anchor_ok": bool(verify_inputs[0] == snapshot["anchor"]),
        "input_ok": torch.equal(verify_inputs[1:], selected),
        "draft_ok": torch.equal(drafts, selected),
        "sampler_ok": torch.equal(valid, target[: accepted + 1]),
        "first_top1": bool(candidates[0, 0] == first),
        "first_topk": bool((candidates[0] == first).any()),
        "first_selected": bool(selected[0] == first),
        "selector_ok": bool(candidates[0, snapshot["edge"].argmax()] == selected[0]),
        "accepted": accepted,
        "emitted": len(valid),
    }


class DraftPrecisionAudit:
    """B1 only. Store small snapshots on-device, read them outside graph capture."""

    def __init__(self, proposer):
        self.width = proposer.query_width
        self.target = Path(proposer.vllm_config.model_config.model)
        self.draft = Path(proposer.speculative_config.draft_model_config.model)
        self.mask = proposer.model.model.mask_token_id
        self.buffers = {}
        self.previous = None
        self.context = None
        self.turn = 0
        self.last_emitted = None
        self.last_verified = False
        self.history_req = None
        self.remaining = 32
        self.totals = Counter()
        proposer.model.model.fc.register_forward_hook(self._context("context_fc"))
        proposer.model.model.hidden_norm.register_forward_hook(self._context("context_norm"))
        for i, layer in enumerate(proposer.model.model.layers):
            # Capture only the draft's own modules, never the shared embedding/head.
            layer.self_attn.register_forward_hook(self._hook(i, "attention"), with_kwargs=True)
            layer.mlp.register_forward_hook(self._hook(i, "mlp"), with_kwargs=True)
            layer.input_layernorm.register_forward_hook(
                self._norm_hook(f"{i}.attention_norm", f"{i - 1}.mlp" if i else None)
            )
            layer.post_attention_layernorm.register_forward_hook(self._norm_hook(f"{i}.mlp_norm", f"{i}.attention"))
            if i == 0:
                layer.register_forward_pre_hook(self._embedding, with_kwargs=True)

        proposer.model.model.norm.register_forward_hook(
            self._norm_hook(None, f"{len(proposer.model.model.layers) - 1}.mlp")
        )

    def _norm_hook(self, norm, previous):
        def capture(module, args, output):
            if previous:
                # Snapshot the output conv and its residual addition separately.
                self.save(previous + "_out", args[0])
                self.save(previous + "_sum", output[1])
            if norm:
                self.save(norm, output[0] if previous else output)

        return capture

    def _context(self, name):
        def capture(module, args, output):
            # The first context lane is accepted for any live B1 row.
            if len(output):
                self._copy(name, output[:1])

        return capture

    def _embedding(self, module, args, kwargs):
        self.save("embedding", kwargs["hidden_states"] if "hidden_states" in kwargs else args[1])

    def _hook(self, i, side):
        def capture(module, args, kwargs, output):
            if side == "attention":
                self.save(f"{i}.conv", kwargs["hidden_states"] if "hidden_states" in kwargs else args[1])
            self.save(f"{i}.{side}", output)

        return capture

    def save(self, name, value):
        if len(value) == self.width:
            self._copy(name, value)

    def _copy(self, name, value):
        if name not in self.buffers:
            self.buffers[name] = torch.empty(value.shape, dtype=value.dtype, device=value.device)
        self.buffers[name].copy_(value)

    def candidates(self, hidden, candidates, unary, scores):
        if candidates.size(0) != 1:
            return
        self.save("hidden", hidden)
        for name, value in (("ids", candidates[0]), ("unary", unary), ("edge", scores[0, 0, 0])):
            self._copy(name, value)

    def proposal(self, proposer, mode, hidden, target_positions, selected, device_prepare):
        if not self.remaining or selected.shape[0] != 1:
            self.previous = None
            return
        req = proposer.runner.input_batch.req_ids[0]
        self.turn += 1
        self.remaining -= 1
        query = proposer.input_ids[: self.width].cpu().clone()
        pos = proposer.positions[: self.width].cpu().flatten()
        data = {name: value.cpu().clone() for name, value in self.buffers.items()}
        data.update(selected=selected[0].cpu().clone(), anchor=query[0], req=req, mode=mode)
        self.previous = data
        fields = dict(
            step=self.turn,
            mode=mode,
            anchor_pos=int(pos[0]),
            mask_ok=bool((query[1:] == self.mask).all()),
            positions_ok=torch.equal(pos, pos[0] + torch.arange(self.width, device="cpu")),
            nonfinite=[
                key
                for key, value in data.items()
                if isinstance(value, torch.Tensor) and value.is_floating_point() and not torch.isfinite(value).all()
            ],
        )
        positions = (target_positions[0] if target_positions.ndim == 2 else target_positions).cpu()
        if pos[-1] < proposer.max_model_len - 1:
            fields.update(check_pages(proposer, pos, positions, device_prepare))
        if self.last_emitted is not None and req == self.history_req:
            # Prefill emits one bonus after the entire prompt, not after one context row.
            if self.last_verified:
                fields["position_after_commit_ok"] = int(pos[0]) == int(positions[0]) + self.last_count
            fields["bonus_ok"] = bool(query[0] == self.last_emitted)
        if self.turn <= 2:
            start, end = int(positions[0]), int(pos[0])
            if (
                0 <= start < end <= 256
                and (
                    start == 0 or (self.context is not None and start == len(self.context) and req == self.context_req)
                )
                and torch.equal(positions[: end - start], torch.arange(start, end, device="cpu"))
            ):
                parts = hidden if isinstance(hidden, (list, tuple)) else [hidden]
                new = torch.cat([h[: end - start].cpu().float() for h in parts], -1)
                self.context = new if not start else torch.cat((self.context, new))
                self.context_req = req
                taps = new.view(len(new), -1, data["hidden"].shape[-1])
                fields["tap_rms"] = [
                    round(float(v), 5) if torch.isfinite(v) else None for v in taps.square().mean((0, 2)).sqrt()
                ]
                try:
                    fields.update(_check_reference(self.target, self.draft, self.context, query, data, start))
                except Exception as error:
                    logger.exception("Q4_DFLASH_AUDIT CPU reference failed")
                    fields["reference_error"] = type(error).__name__
            else:
                fields["reference_skipped"] = "need_contiguous_short_context_from_position_zero"
        _emit(event="draft", **fields)

    def verify(self, runner, metadata, winners, sampled):
        previous, self.previous = self.previous, None
        self.last_emitted = None
        if sampled.shape[0] != 1 or not (self.remaining or previous):
            return
        emitted = sampled[0].cpu()
        valid = emitted[emitted >= 0]
        if valid.numel():
            self.last_emitted = valid[-1].clone()
            self.last_count = len(valid)
            self.history_req = runner.input_batch.req_ids[0]
        self.last_verified = False
        if previous is None or metadata is None or previous["req"] != runner.input_batch.req_ids[0]:
            return
        if list(metadata.num_draft_tokens) != [self.width - 1]:
            return
        self.last_verified = True
        result = check_verify(
            previous,
            runner.input_ids.gpu[: self.width].cpu(),
            metadata.draft_token_ids.cpu(),
            winners.flatten().cpu()[: self.width],
            emitted,
        )
        _emit(event="verify", step=self.turn, proposal_mode=previous["mode"], **result)
        self.totals.update(result)
        self.totals["steps"] += 1
        if self.totals["steps"] in (8, 16, 32):
            _emit(event="counts", **self.totals)
