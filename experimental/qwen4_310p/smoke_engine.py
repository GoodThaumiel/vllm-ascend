# SPDX-License-Identifier: Apache-2.0
"""Internal MRv1 regression with the release key/shape manifest and synthetic tensors.

The manifest maps original checkpoint keys to [safetensors dtype, shape].
This exercises scheduling, weight dispatch and generation, not text quality.
Run in one process with VLLM_ENABLE_V1_MULTIPROCESSING=0.
"""

import argparse
import json
import re
import shutil
import tempfile
from pathlib import Path
from unittest.mock import patch

import torch
from prepare_w8a8 import description
from vllm import LLM, SamplingParams
from vllm.model_executor.model_loader.default_loader import DefaultModelLoader


def check_modelslim(model, scales):
    """Before NZ conversion, check all packed scales against the written channels."""
    layers = model.language_model.model.layers
    table = layers[1].ple.ple_embedding.ngram_embedding.weight
    assert table.device.type == "cpu" and table.dtype == torch.float16

    for i, layer in enumerate(layers):
        stem = f"model.language_model.layers.{i}."

        def check(weight, scale, *names, stem=stem):
            expected = torch.cat([scales.pop(stem + name + ".weight_scale") for name in names])
            assert weight.dtype == torch.int8 and scale.dtype == torch.float32, names
            torch.testing.assert_close(scale.cpu().reshape(-1, 1), expected, atol=0, rtol=0)

        def linear(module, *names, check=check, stem=stem):
            flags = [stem + name + ".weight_scale" in scales for name in names]
            if any(flags):
                assert all(flags), names
                check(module.weight, module.weight_scale, *names)
            else:
                assert module.weight.dtype == torch.float16, names

        if i < 3:
            attn = layer.linear_attn
            linear(attn.in_proj_qkvz, "linear_attn.in_proj_qkv", "linear_attn.in_proj_z")
            linear(attn.in_proj_ba, "linear_attn.in_proj_b", "linear_attn.in_proj_a")
            assert attn.out_proj.weight.dtype == torch.float16
        else:
            attn = layer.self_attn
            linear(attn.qkv_proj, "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj")
            linear(attn.o_proj, "self_attn.o_proj")
            linear(attn.indexer.index_qk_proj, "self_attn.indexer.index_qk_proj")
        shared = layer.mlp.shared_expert
        linear(shared.gate_up_proj, "mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj")
        linear(shared.down_proj, "mlp.shared_expert.down_proj")
        routed = layer.mlp.experts.routed_experts
        for expert in range(routed.w13_weight.shape[0]):
            base = f"mlp.experts.{expert}."
            check(routed.w13_weight[expert], routed.w13_weight_scale[expert], base + "gate_proj", base + "up_proj")
            check(routed.w2_weight[expert], routed.w2_weight_scale[expert], base + "down_proj")
    assert not scales, list(scales)[:5]
    print("ModelSlim INT8 / FP32 packed scales and CPU PLE verified", flush=True)


def write_shards(root, tensors):
    """Exercise 0.30's actual safetensors discovery, iteration and packed loaders."""
    from safetensors.torch import save_file

    chunk, files, size = {}, [], 0
    for key, tensor in tensors:
        chunk[key] = tensor.contiguous()
        size += tensor.nbytes
        if size >= 24 * 1024**2:
            path = root / f"{len(files)}.part"
            save_file(chunk, str(path))
            files.append((path, list(chunk)))
            chunk, size = {}, 0
    if chunk:
        path = root / f"{len(files)}.part"
        save_file(chunk, str(path))
        files.append((path, list(chunk)))
    index = {}
    for i, (path, keys) in enumerate(files, 1):
        name = f"quant_model_weights-{i:05d}-of-{len(files):05d}.safetensors"
        path.rename(root / name)
        index.update(dict.fromkeys(keys, name))
    (root / "quant_model_weights.safetensors.index.json").write_text(json.dumps({"weight_map": index}))


def run(
    root,
    config,
    manifest,
    w8a8,
    graph=False,
    modelslim=None,
    prefix=False,
    mnbt=1024,
    mtp=0,
    dflash2=None,
    capture_batches=None,
):
    text = config["text_config"]
    text.update(
        num_hidden_layers=4,
        layer_types=text["layer_types"][:4],
        num_experts=16,
        num_experts_per_tok=8,
        ngram_vocab_size_base=128,
        max_position_embeddings=4200,
        vocab_size=4096,
        eos_token_id=4,
        bos_token_id=4,
    )
    if mtp:
        # Match per-rank TP2 GDN geometry in this TP1 test.
        text.update(linear_num_key_heads=8, linear_num_value_heads=16)
    (root / "config.json").write_text(json.dumps(config))
    if modelslim:
        shutil.copyfile(modelslim, root / "quant_model_description.json")
    elif w8a8:
        (root / "quant_model_description.json").write_text(json.dumps(description(manifest, text)))

    scales = {}
    hashes = {}

    def tensors(model):
        generator = torch.Generator(device="cpu").manual_seed(42)
        for key, (dtype, shape) in sorted(manifest.items()):
            if key.startswith("model.visual.") or ((not mtp or dflash2) and key.startswith("mtp.")):
                # One sentinel per ignored key tests language-only filtering.
                if modelslim:
                    yield key, torch.zeros(1, device="cpu", dtype=torch.bfloat16)
                continue
            layer = re.search(r"layers\.(\d+)", key)
            if layer and int(layer.group(1)) >= 4:
                continue
            shape = list(shape)
            if mtp and ".linear_attn." in key and not key.endswith(".norm.weight"):
                shape[1 if key.endswith("out_proj.weight") else 0] //= 2
            if shape[0] == 248320:
                shape[0] = 4096
            expert = re.search(r"\.experts\.(\d+)\.", key)
            if expert and int(expert.group(1)) >= text["num_experts"]:
                continue
            if ("experts." in key and not expert) or key.endswith(".mlp.gate.weight"):
                shape[0] = 16
            if ".shard_" in key:
                shape[0] = 24
            if ".ple.ple_embedding." in key and ".shard_" not in key:
                name = key.split(".")[-1]
                exact = getattr(model.language_model.model.layers[1].ple.ple_embedding, name).clone()
                hashes[name] = exact
                yield key, exact.to({"I64": torch.int64, "BF16": torch.bfloat16}[dtype])
            elif dtype == "I8":
                yield key, torch.randint(-64, 64, shape, dtype=torch.int8, device="cpu", generator=generator)
            elif dtype == "F32":
                tensor = torch.zeros(shape, device="cpu", dtype=torch.float32)
                if key.endswith(".weight_scale"):
                    tensor.uniform_(0.0001, 0.0002, generator=generator)
                    scales[key] = tensor
                elif not key.endswith(".weight_offset"):
                    tensor.uniform_(-0.01, 0.01, generator=generator)
                yield key, tensor
            else:
                yield (
                    key,
                    torch.empty(shape, dtype=torch.bfloat16, device="cpu").uniform_(-0.01, 0.01, generator=generator),
                )

    original = DefaultModelLoader.load_weights

    def load(loader, model, model_config):
        if modelslim:
            if dflash2 and hasattr(model, "model") and hasattr(model.model, "candidate_selector"):
                original(loader, model, model_config)
                print("DFlash2 weights loaded", flush=True)
                return
            if mtp and hasattr(model, "model") and hasattr(model.model, "mtp_start_layer_idx"):
                original(loader, model, model_config)
                print("MTP weights loaded", flush=True)
                return
            write_shards(root, tensors(model))
            original(loader, model, model_config)
            embedding = model.language_model.model.layers[1].ple.ple_embedding
            assert len(hashes) == 3
            for name, expected in hashes.items():
                torch.testing.assert_close(getattr(embedding, name), expected, atol=0, rtol=0)
            print("Exact int64 PLE hash buffers verified", flush=True)
            check_modelslim(model, scales)
        else:
            with patch.object(loader, "get_all_weights", return_value=tensors(model)):
                original(loader, model, model_config)

    # Diagnostic hooks live only in this single-process probe.
    checks = {"verify": 0, "mixed": 0, "flush": 0, "max_width": 0, "draft": 0}
    if mtp:
        from vllm_ascend._310p.ops.fla import gdn_310
        from vllm_ascend._310p.ops.qwen4_qsa import DraftQSA310

        verify = gdn_310.replayssm_sd_310p_decode
        draft = DraftQSA310.forward

        from vllm.forward_context import get_forward_context

        from vllm_ascend.compilation.acl_graph import ACLGraphWrapper

        replay = ACLGraphWrapper.__call__
        captured = {}
        checks.update(target_replays=0, draft_replays=0, target_by_tokens={}, draft_by_tokens={})

        def count_replay(wrapper, *args, **kwargs):
            ctx = get_forward_context()
            desc = ctx.batch_descriptor
            entry = wrapper.concrete_aclgraph_entries.get(desc)
            ready = entry and entry.aclgraph is not None and ctx.cudagraph_runtime_mode == wrapper.runtime_mode
            result = replay(wrapper, *args, **kwargs)
            if ready:
                if getattr(ctx, "qwen4_decode", None) is not None and not ctx.qwen4_step.dummy:
                    checks["target_replays"] += 1
                    counts = checks["target_by_tokens"]
                    counts[desc.num_tokens] = counts.get(desc.num_tokens, 0) + 1
                    for layer, meta in captured[desc]:
                        check_status(layer, meta)
                elif getattr(wrapper.runnable, "__name__", None) == "_run_merged_draft":
                    checks["draft_replays"] += 1
                    counts = checks["draft_by_tokens"]
                    counts[desc.num_tokens] = counts.get(desc.num_tokens, 0) + 1
            return result

        ACLGraphWrapper.__call__ = count_replay

        def check_verify(layer, query, key, value, g, beta, metadata):
            result = verify(layer, query, key, value, g, beta, metadata)
            if graph and torch.npu.is_current_stream_capturing():
                captured.setdefault(get_forward_context().batch_descriptor, []).append((layer, metadata))
            elif not getattr(get_forward_context().qwen4_step, "dummy", False):
                check_status(layer, metadata)
            return result

        def check_status(layer, metadata):
            rows = metadata.replayssm_sd_lengths.numel()
            for status in (
                metadata.replayssm_sd_cursor_status[:rows],
                layer._replayssm_sd_verify_status[: rows * 32],
                layer._replayssm_sd_compact_status[: rows * 64],
            ):
                assert not status.cpu().any(), status
            checks["verify"] += 1
            checks["mixed"] += int(metadata.num_prefills > 0)
            checks["flush"] += int(metadata.replayssm_sd_flush[:rows].cpu().sum())
            checks["max_width"] = max(checks["max_width"], int(metadata.replayssm_sd_lengths.cpu().max()))

        def check_draft(layer, *args, **kwargs):
            checks["draft"] += 1
            return draft(layer, *args, **kwargs)

        gdn_310.replayssm_sd_310p_decode = check_verify
        DraftQSA310.forward = check_draft

    page_size = 768 if dflash2 else 640
    with patch.object(DefaultModelLoader, "load_weights", load):
        model = LLM(
            model=str(root),
            tensor_parallel_size=1,
            skip_tokenizer_init=True,
            dtype="float16",
            enforce_eager=not graph,
            compilation_config={
                "cudagraph_mode": "FULL_DECODE_ONLY",
                "cudagraph_capture_sizes": [i * (mtp + 1) for i in (capture_batches or ((1,) if dflash2 else (1, 2)))],
            }
            if graph
            else {},
            language_model_only=True,
            enable_prefix_caching=prefix,
            mamba_cache_mode="align" if prefix else "none",
            async_scheduling=False,
            hf_overrides={"aux_hidden_state": "hc_mix"} if dflash2 else {},
            speculative_config={
                "method": "dflash",
                "model": str(dflash2.resolve()),
                "num_speculative_tokens": mtp,
                "draft_tensor_parallel_size": 1,
                "draft_sample_method": "greedy",
            }
            if dflash2
            else {"method": "mtp", "num_speculative_tokens": mtp}
            if mtp
            else None,
            max_model_len=4200,
            block_size=page_size if mtp else None,
            max_num_seqs=4,
            max_num_batched_tokens=mnbt,
            mamba_cache_dtype="float16",
            mamba_ssm_cache_dtype="float16",
            quantization="ascend" if w8a8 or modelslim else None,
            kv_cache_memory_bytes=512 * 1024**2,
            # The 310P automatic planner may otherwise occupy the entire
            # card for a four-layer proxy. Leave space for graph capture.
            num_gpu_blocks_override=128 if prefix else None,
            additional_config={
                "replayssm_sd": bool(mtp),
                "prefill_gdn_flat_cat": True,
                "prefill_gdn_index_ops": True,
                "prefill_qkvz_pad_row": True,
                "prefill_attn_q_norm": True,
                "prefill_moe_route_metadata": True,
            }
            if modelslim
            else {},
            disable_log_stats=True,
        )
    params = SamplingParams(
        temperature=0, max_tokens=8, ignore_eos=True, detokenize=False, logprobs=3 if prefix else None
    )
    if prefix:

        def generate(ids):
            result = model.generate([{"prompt_token_ids": seq} for seq in ids], params, use_tqdm=False)
            for seq, req in zip(ids, result, strict=True):
                print(
                    json.dumps(
                        {
                            "size": len(seq),
                            "top": [
                                {k: round(v.logprob, 5) for k, v in row.items()} for row in req.outputs[0].logprobs
                            ],
                            "cached": req.num_cached_tokens,
                            "output": list(req.outputs[0].token_ids),
                        }
                    ),
                    flush=True,
                )
            return result

        def match(a, b, label):
            left, right = a.outputs[0].token_ids, b.outputs[0].token_ids
            assert len(left) == len(right) == 8
            assert left == right, (label, left, right)

        ids = list(range(10, 3610))
        warm = ids[:1600]
        shared = len(warm) // page_size * page_size
        repeated = len(ids) // page_size * page_size
        other = ids[:1600] + list(reversed(ids[1600:]))
        assert generate([warm])[0].num_cached_tokens == 0
        hot = generate([ids, other])
        assert all(req.num_cached_tokens == shared for req in hot)
        repeat = generate([other, ids])
        same = generate([ids, other])
        for req, ref in zip(same, reversed(repeat), strict=True):
            assert req.num_cached_tokens == ref.num_cached_tokens == repeated
            match(req, ref, "reordered cache hits")

        # Changing the prefill split also changes whether early decode steps
        # share a forward with another prompt. Report that comparison separately.
        for a, b in zip(hot, same, strict=True):
            left, right = a.outputs[0], b.outputs[0]
            first = next((i for i in range(8) if left.token_ids[i] != right.token_ids[i]), None)
            print(json.dumps({"cross_split_first_difference": first}), flush=True)
            if first is not None:
                # Only report a near tie when both runs actually rank the
                # differing tokens first and second on the same history.
                pair = {left.token_ids[first], right.token_ids[first]}
                for scores in (left.logprobs[first], right.logprobs[first]):
                    best = sorted(scores, key=lambda token: scores[token].logprob, reverse=True)[:2]
                    assert set(best) == pair, (first, pair, scores)
                    assert scores[best[0]].logprob - scores[best[1]].logprob < 0.01, (first, scores)

        assert model.reset_prefix_cache()
        cold = generate([ids, other])
        assert cold[0].num_cached_tokens == 0
        for a, b in zip(hot, cold, strict=True):
            match(a, b, "two requests, warm vs reset")
        assert model.reset_prefix_cache()
        single_cold = generate([ids])[0]
        assert single_cold.num_cached_tokens == 0
        assert model.reset_prefix_cache()
        assert generate([warm])[0].num_cached_tokens == 0
        single_hit = generate([ids])[0]
        single_repeat = generate([ids])[0]
        assert (single_hit.num_cached_tokens, single_repeat.num_cached_tokens) == (shared, repeated)
        match(single_cold, single_hit, f"single request, 0 vs {shared}")
        match(single_cold, single_repeat, f"single request, 0 vs {repeated}")
        if dflash2:
            if graph and capture_batches:
                # A successful capture alone does not demonstrate replay at B4.
                # Use different prompts that fit in one prefill batch, then
                # revisit B1 to check that the smaller graph still works.
                for batch in sorted(set(capture_batches), reverse=True):
                    slots = batch * (mtp + 1)
                    prompts = [list(range(10 + i, 74 + i)) for i in range(batch)]
                    counts = [checks["target_by_tokens"], checks["draft_by_tokens"]]
                    before = [c.get(slots, 0) for c in counts]
                    requests = generate(prompts)
                    assert all(len(req.outputs[0].token_ids) == 8 for req in requests)
                    assert all(c.get(slots, 0) > n for c, n in zip(counts, before, strict=True)), checks
            params.max_tokens = 40
            result = generate([ids[: repeated - 2]])[0]
            assert len(result.outputs[0].token_ids) == 40
            assert checks["verify"] and checks["flush"] and checks["max_width"] == mtp + 1, checks
            if graph:
                assert checks["target_replays"] and checks["draft_replays"], checks
            checks.pop("draft")  # The MTP-only DraftQSA hook is not used by DFlash2.
            print(json.dumps({"dflash2": mtp, "status": "PASSED", **checks}), flush=True)
            return
        if mtp:
            # Cross a page and at least two ring windows. Subsequent queries
            # must not reuse the generated suffix as part of a prompt hit.
            # A different token immediately after the boundary invalidates
            # the draft key at the last position of the otherwise equal page.
            changed = ids[:3200] + [7] + ids[3201:]
            assert generate([changed])[0].num_cached_tokens < 3200
            params.max_tokens = 40
            result = generate([ids[:3198]])[0]
            assert len(result.outputs[0].token_ids) == 40
            # Random draft weights rarely accept anything. Feed the real
            # proposer alternating greedy prefixes and a deliberate rejection,
            # without bypassing model execution or the rejection sampler.
            from vllm_ascend.spec_decode.llm_base_proposer import AscendSpecDecodeBaseProposer

            prompt_length = 3198
            expected = list(result.outputs[0].token_ids)
            original_propose = AscendSpecDecodeBaseProposer._propose
            offsets = []

            def controlled(proposer, **kwargs):
                (row,) = proposer.runner._q4_draft_step.rows
                indices = kwargs["token_indices_to_sample"]
                last = row.end - 1 if indices is None else int(indices[0].item())
                start = row.past + last + 2 - prompt_length
                proposed = original_propose(proposer, **kwargs)
                if start > 0:
                    offsets.append(start)
                if 0 < start < len(expected):
                    tokens = expected[start : start + mtp]
                    keep = (mtp, 0, mtp // 2)[(len(offsets) - 1) % 3]
                    if keep < len(tokens):
                        tokens[keep] = (tokens[keep] + 1) % 4096
                    # 310P can corrupt the unused tail of a partial device slice.
                    # Construct a complete row with in-vocabulary filler instead.
                    proposed = proposed.new_tensor([tokens + [0] * (mtp - len(tokens))])
                    assert proposed.cpu().tolist() == [tokens + [0] * (mtp - len(tokens))]
                return proposed

            with patch.object(AscendSpecDecodeBaseProposer, "_propose", controlled):
                forced = generate([ids[:3198]])[0]
            print(json.dumps({"controlled_offsets": offsets, "tokens": forced.outputs[0].token_ids}), flush=True)
            first = next((i for i, t in enumerate(forced.outputs[0].token_ids) if t != expected[i]), None)
            assert len(forced.outputs[0].token_ids) == len(expected)
            if first is not None:
                pair = {expected[first], forced.outputs[0].token_ids[first]}
                for req in (result, forced):
                    scores = req.outputs[0].logprobs[first]
                    best = sorted(scores, key=lambda token: scores[token].logprob, reverse=True)[:2]
                    assert set(best) == pair and scores[best[0]].logprob - scores[best[1]].logprob < 0.01, scores
                print(json.dumps({"controlled_near_tie": first, "pair": sorted(pair)}), flush=True)
                # A near tie can itself prevent full acceptance. Exercise a
                # separate, unambiguous full window and the following step.
                offsets.clear()
                expected = list(single_hit.outputs[0].token_ids)
                params.max_tokens = mtp + 3
                prompt_length = len(ids)
                with patch.object(AscendSpecDecodeBaseProposer, "_propose", controlled):
                    extra = generate([ids])[0]
                assert list(extra.outputs[0].token_ids)[: mtp + 1] == expected[: mtp + 1]
                assert offsets[:2] == [1, mtp + 2], offsets
            else:
                assert offsets[:3] == [1, mtp + 2, mtp + 3], offsets
            params.max_tokens = 8
            assert checks["draft"] and checks["verify"] and checks["flush"]
            assert checks["max_width"] == mtp + 1
            if graph:
                assert checks["target_replays"] and checks["draft_replays"], checks
            print(json.dumps({"mtp": mtp, "status": "PASSED", **checks}), flush=True)
        return
    previous = {}
    for lengths in [[16, 8], [2111, 16], [3600, 3597, 2099]]:
        out = model.generate([{"prompt_token_ids": list(range(10, 10 + n))} for n in lengths], params, use_tqdm=False)
        for n, result in zip(lengths, out, strict=True):
            tokens = list(result.outputs[0].token_ids)
            assert len(tokens) == 8 and all(0 <= token < 4096 for token in tokens)
            print(json.dumps({"input": n, "output": tokens, "repeat": n in previous}), flush=True)
            if n in previous:
                assert previous[n] == tokens
            previous[n] = tokens


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("manifest", type=Path)
    quant = parser.add_mutually_exclusive_group()
    quant.add_argument("--w8a8", action="store_true")
    quant.add_argument(
        "--modelslim",
        action="store_true",
        help="Simulate offline INT8 shards using the config directory's quant_model_description.json",
    )
    parser.add_argument("--mnbt", type=int, default=1024)
    parser.add_argument("--dflash2", type=Path)
    parser.add_argument("--capture-batches", type=int, nargs="+", choices=(1, 2, 4))
    parser.add_argument("--mtp", type=int, choices=range(1, 8), default=0)
    parser.add_argument("--prefix", action="store_true")
    parser.add_argument("--graph", action="store_true")
    args = parser.parse_args()
    if args.dflash2 and not args.mtp:
        parser.error("--dflash2 also requires the speculative width via --mtp")
    if args.mtp and (not args.modelslim or not args.prefix):
        parser.error("--mtp requires --modelslim --prefix")
    with tempfile.TemporaryDirectory() as directory:
        run(
            Path(directory),
            json.loads(args.config.read_text()),
            json.loads(args.manifest.read_text()),
            args.w8a8,
            args.graph,
            args.config.with_name("quant_model_description.json") if args.modelslim else None,
            args.prefix,
            args.mnbt,
            args.mtp,
            args.dflash2,
            args.capture_batches,
        )
