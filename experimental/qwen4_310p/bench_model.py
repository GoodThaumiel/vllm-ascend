# SPDX-License-Identifier: Apache-2.0
"""Synthetic TP2 per-rank proxy. Compare a Qwen3.6-style control with Qwen4.

This script uses four layers of random weights, single-rank Gloo, and real
vLLM-Ascend ops. It does not simulate communication or scheduler costs.
"""

import argparse
import json
import shutil
import tempfile
from pathlib import Path
from unittest.mock import patch

from prepare_w8a8 import description


def run(config_path, manifest, root):
    from vllm.engine.arg_utils import EngineArgs

    shutil.copy(config_path, root / "config.json")
    (root / "quant_model_description.json").write_text(
        json.dumps(description(manifest, {"num_experts": 256, "num_hidden_layers": 4}))
    )
    cfg = EngineArgs(
        model=str(root),
        quantization="ascend",
        tensor_parallel_size=1,
        dtype="float16",
        enforce_eager=True,
        skip_tokenizer_init=True,
        language_model_only=True,
        enable_prefix_caching=False,
        async_scheduling=False,
        max_model_len=4200,
        max_num_seqs=64,
        max_num_batched_tokens=8192,
        additional_config={
            "prefill_gdn_flat_cat": True,
            "prefill_gdn_index_ops": True,
            "prefill_qkvz_pad_row": True,
            "prefill_attn_q_norm": True,
            "prefill_moe_route_metadata": True,
        },
        mamba_cache_dtype="float16",
        mamba_ssm_cache_dtype="float16",
    ).create_engine_config()
    print(cfg.model_config.architecture, cfg.model_config.uses_mrope, cfg.model_config.hf_text_config.rope_parameters)
    import torch
    from vllm.config import set_current_vllm_config
    from vllm.distributed import ensure_model_parallel_initialized, init_distributed_environment

    from vllm_ascend.ascend_config import init_ascend_config
    from vllm_ascend.utils import adapt_patch, register_ascend_customop

    adapt_patch()
    from vllm_ascend.utils import bootstrap_custom_op_env, enable_custom_op

    bootstrap_custom_op_env(include_vendor_lib=True)
    enable_custom_op()
    import vllm_ascend.vllm_ascend_C  # noqa: F401

    register_ascend_customop(cfg)
    init_ascend_config(cfg)
    from vllm_ascend.patch.worker.patch_qwen4_310p import Qwen4ExpForConditionalGeneration

    config = cfg.model_config.hf_text_config
    config.ngram_vocab_size_base = 128
    config.num_hidden_layers = 4
    config.layer_types = config.layer_types[:4]
    config.num_experts = 256
    config.num_attention_heads = 8
    config.num_key_value_heads = 1
    config.linear_num_key_heads = 8
    config.linear_num_value_heads = 16
    config.moe_intermediate_size = 256
    config.shared_expert_intermediate_size = 256
    config.num_experts_per_tok = 8
    config.max_position_embeddings = 4200
    config.vocab_size = 4096
    cfg.model_config.hf_config.vocab_size = 4096
    print("dist")
    with set_current_vllm_config(cfg):
        init_distributed_environment(
            world_size=1, rank=0, local_rank=0, distributed_init_method=(root / "local-init").as_uri(), backend="gloo"
        )
        ensure_model_parallel_initialized(1, 1)
        print("construct model")
        torch.set_default_dtype(torch.float16)
        torch.npu.set_compile_mode(jit_compile=False)
        from vllm_ascend._310p import worker_310p as worker
        from vllm_ascend._310p.quantization.methods import w8a8_dynamic

        for load in (
            worker.load_compute_wy_library,
            worker.load_prefill_conv_library,
            worker.load_prefill_gmm_library,
            worker.load_prefill_route_library,
            worker.load_prefill_q_norm_library,
            worker.load_prefill_hidden_norm_library,
            worker.load_prefill_gated_norm_library,
        ):
            path = load()
            if path is None:
                raise RuntimeError(f"Missing mixed192-serve library for {load.__name__}")
            print("loaded", path)
        from vllm.model_executor.model_loader.utils import configure_quant_config

        configure_quant_config(cfg.quant_config, Qwen4ExpForConditionalGeneration)
        print(type(cfg.quant_config))
        with torch.device("npu:0"):
            m = Qwen4ExpForConditionalGeneration(vllm_config=cfg, prefix="")
        print("done", len(list(m.parameters())), cfg.compilation_config.static_forward_context.keys())
        torch.manual_seed(42)
        with torch.no_grad():
            for name, p in m.named_parameters():
                if name.endswith("weight_scale"):
                    p.fill_(0.0001)
                elif name.endswith("weight_offset") or "norm" in name:
                    p.zero_()
                elif p.dtype == torch.int8:
                    p.copy_(torch.randint(-64, 64, p.shape[-2:], dtype=torch.int8).to(p.device).expand_as(p))
                elif "A_log" in name or "dt_bias" in name:
                    p.fill_(-2)
                else:
                    p.uniform_(-0.01, 0.01)

        from vllm.model_executor.model_loader.utils import process_weights_after_loading

        process_weights_after_loading(m, cfg.model_config, torch.device("npu:0"))
        print("weights done", m.language_model.model.layers[1].ple.ple_embedding.ngram_embedding.weight.device)
        torch.npu.synchronize()
        from vllm.forward_context import get_forward_context
        from vllm.v1.worker.workspace import init_workspace_manager

        from vllm_ascend._310p.ops.qwen4_state import Step
        from vllm_ascend.ascend_forward_context import set_ascend_forward_context
        from vllm_ascend.ops.rotary_embedding import set_cos_and_sin, update_cos_sin

        dev = torch.device("npu:0")
        init_workspace_manager(dev, num_ubatches=1)
        set_cos_and_sin(cfg, 64, 1, torch.float16, dev)
        import statistics
        import time

        import torch_npu
        from vllm.model_executor.models.qwen3_next import Qwen3NextAttention
        from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata

        from vllm_ascend._310p.attention.attention_mask import AttentionMaskBuilder310
        from vllm_ascend._310p.attention.attention_v1 import AscendAttentionState, AscendMetadata
        from vllm_ascend._310p.attention.metadata_builder import set_query_lens_cpu
        from vllm_ascend._310p.ops.qwen4_state import Row

        AttentionMaskBuilder310(dev, 4224)
        layers = m.language_model.model.layers
        for layer in layers:
            scheme = layer.mlp.experts.routed_experts.quant_method.quant_method
            assert hasattr(scheme, "prefill_gmm_tp2")
            # This process hosts a single pre-sharded TP2 slice. Never change service dispatch.
            scheme.prefill_gmm_tp2 = True
        att = layers[3].self_attn
        print("layers", att.attn.layer_name, att.num_heads, att.num_kv_heads)

        def cache():
            return torch_npu.npu_format_cast(torch.zeros(64 * 66, 16, 64, 16, device=dev, dtype=torch.float16), 29)

        att.attn.kv_cache = (cache(), cache())
        for layer in layers[:3]:
            layer.linear_attn.kv_cache = (
                torch.zeros(65, 3, 4096, device=dev),
                torch.zeros(65, 16, 128, 128, device=dev),
            )
        layers[1].ple.history.zero_()
        att.indexer.tail.zero_()
        att.indexer.keys.zero_()
        weight = torch.ones(2048, device=dev)

        def reset():
            att.indexer.keys.zero_()
            att.indexer.tail.zero_()
            layers[1].ple.history.zero_()
            for layer in layers[:3]:
                for state in layer.linear_attn.kv_cache:
                    state.zero_()

        def measure(batch, n, past):
            def timed(tag, f):
                reset()
                y = f()
                torch.npu.synchronize()
                times = []
                for _ in range(5):
                    reset()
                    torch.npu.synchronize()
                    t = time.perf_counter()
                    y = f()
                    torch.npu.synchronize()
                    times.append(round((time.perf_counter() - t) * 1e3, 3))
                print(
                    "TIMES",
                    tag,
                    batch,
                    n,
                    past,
                    statistics.median(times),
                    times,
                    y.shape,
                    y.cpu().float().abs().max().item(),
                    flush=True,
                )
                assert y.cpu().isfinite().all()

            decode = n == batch
            length = n // batch
            ids = torch.arange(n, dtype=torch.long) % 4096
            offsets = torch.arange(batch + 1, dtype=torch.int32) * length
            rows = tuple(Row(i * length, (i + 1) * length, past, i) for i in range(batch))
            step = Step(rows, ids, offsets, torch.zeros(batch, 2, dtype=torch.long))
            pos = (torch.arange(length) + past).repeat(batch).to(dev)
            update_cos_sin(pos)
            gd = GDNAttentionMetadata(
                0 if decode else batch,
                0 if decode else n,
                batch if decode else 0,
                n if decode else 0,
                0,
                0,
                n,
                has_initial_state=torch.full((batch,), past > 0, dtype=torch.bool, device=dev),
                non_spec_query_start_loc=offsets.to(dev),
                non_spec_state_indices_tensor=torch.arange(1, batch + 1, device=dev, dtype=torch.int32),
            )
            gd.non_spec_chunk_host_offsets = offsets.long()
            state = AscendAttentionState.DecodeOnly if decode else AscendAttentionState.ChunkedPrefill
            lens = torch.full((batch,), length + past, dtype=torch.int32)
            at = AscendMetadata(
                attn_state=state,
                num_actual_tokens=n,
                num_prefills=gd.num_prefills,
                num_decodes=gd.num_decodes,
                seq_lens=lens.to(dev),
                seq_lens_cpu=lens,
                seq_lens_list=lens.tolist(),
                block_tables=torch.arange(batch * 66, dtype=torch.int32, device=dev).view(batch, 66),
                slot_mapping=(torch.arange(batch) * 4224 + past)[:, None]
                .add(torch.arange(length)[None, :])
                .int()
                .flatten()
                .to(dev),
                query_start_loc=offsets.to(dev),
                causal=True,
            )
            set_query_lens_cpu(at, torch.full((batch,), length, dtype=torch.int32))
            md = {layer.linear_attn.prefix: gd for layer in layers[:3]}
            md[att.attn.layer_name] = at
            with (
                torch.inference_mode(),
                set_ascend_forward_context(md, cfg, num_tokens=n, num_actual_tokens=n, model_instance=m),
            ):
                get_forward_context().qwen4_step = step
                ids_npu = ids.to(dev)
                x = torch.randn(n, 2048, dtype=torch.float16, device=dev) * 0.1

                def run_q3():
                    get_forward_context().moe_layer_index = 0
                    h = x
                    for i, layer in enumerate(layers):
                        norm = torch_npu.npu_rms_norm(h, weight, 1e-6)[0]
                        y = (
                            layer.linear_attn(hidden_states=norm)
                            if i < 3
                            else Qwen3NextAttention.forward(att, positions=pos, hidden_states=norm)
                        )
                        h = h + y
                        h = h + layer.mlp(torch_npu.npu_rms_norm(h, weight, 1e-6)[0])
                    return h

                def run_q4(engram=False):
                    get_forward_context().moe_layer_index = 0
                    h = x.repeat(1, 4)
                    y = inj = None
                    for i, layer in enumerate(layers):
                        if i == 1 and not engram:
                            h, inp, inj = layer.attn_hyper_connection.combine_and_mix(h, y, inj)
                            y = layer.linear_attn(hidden_states=inp)
                            h, inp, inj = layer.mlp_hyper_connection.combine_and_mix(h, y, inj)
                            y = layer.mlp(inp)
                        else:
                            h, y, inj = layer(
                                positions=pos,
                                hidden_states=h,
                                prev_block_output=y,
                                prev_injection=inj,
                                input_ids=ids_npu,
                                query_start_loc=offsets,
                                ngram_context=step.history,
                            )
                    return y

                print("begin", batch, n, past)

                def run_model():
                    get_forward_context().moe_layer_index = 0
                    h = m(input_ids=ids_npu, positions=pos, query_start_loc=offsets, ngram_context=step.history)
                    return m.compute_logits(h.index_select(0, offsets[1:].to(dev) - 1))

                reset()
                # Check actual dispatch without adding any hooks to the timed runs.
                with patch.object(w8a8_dynamic, "prefill_gmm_ops", wraps=w8a8_dynamic.prefill_gmm_ops) as gmm:
                    logits = run_model().cpu().float()
                    print("prefill GMM calls", gmm.call_count)
                assert torch.isfinite(logits).all() and logits.abs().max() > 0
                print("logits", logits.abs().max().item())
                timed("q36", run_q3)
                timed("q4", run_q4)
                timed("q4_ple", lambda: run_q4(True))

        for batch, n, past in [
            (64, 64, 3799),
            (64, 64, 3800),
            (1, 3600, 0),
            (1, 2102, 1498),
            (2, 7200, 0),
            (3, 6306, 1498),
        ]:
            measure(batch, n, past)
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("index", type=Path, help="model.safetensors.index.json or a names-only manifest")
    args = parser.parse_args()
    index = json.loads(args.index.read_text())
    with tempfile.TemporaryDirectory() as temp:
        run(args.config, index.get("weight_map", index), Path(temp))
