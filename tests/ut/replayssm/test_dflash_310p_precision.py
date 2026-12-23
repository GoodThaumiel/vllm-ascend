# SPDX-License-Identifier: Apache-2.0
import json
import tempfile
import unittest
from pathlib import Path
from runpy import run_path
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[3]
audit = run_path(str(ROOT / "vllm_ascend/_310p/dflash_precision.py"))
handoff = run_path(str(ROOT / "vllm_ascend/_310p/dflash_handoff.py"))
wide = run_path(str(ROOT / "vllm_ascend/_310p/dflash_residual.py"))


class PrecisionTest(unittest.TestCase):
    def test_wide_residual(self):
        # An output tap can overflow although each input fits in FP16.
        x = torch.full((8, 16), 32768.0, dtype=torch.float16)
        kernel = torch.full((2, 16), 2.0, dtype=x.dtype)
        delta = torch.zeros(8, 2, 1, dtype=x.dtype)
        conv = handoff["grouped_draft_conv"]
        self.assertFalse(torch.isfinite(conv(x, delta, kernel, 4)).all())
        update = conv(x.float(), delta.float(), kernel.float(), 4)
        self.assertEqual(update[:, 0].tolist(), [65536, 131072, 131072, 131072] * 2)
        weight = torch.linspace(0.5, 1.5, 16).half()
        norm = wide["DraftResidualNorm"](NS(weight=weight, variance_epsilon=1e-6))
        normalized, total = norm(update, x)
        self.assertEqual(total.dtype, torch.float32)
        torch.testing.assert_close(total, update + x.float())
        torch.testing.assert_close(normalized, audit["_norm"](total, weight.float()).half())

    def test_scaled_swiglu_preserves_gate_and_restores_tp_sum(self):
        def act(pair):
            gate, up = pair.chunk(2, -1)
            return torch.nn.functional.silu(gate) * up

        def down(x):
            return x * 4, None

        pair = torch.tensor([[512, 1, -1, 0, 256, 8, 16, -3]], dtype=torch.float16)
        self.assertFalse(torch.isfinite(act(pair)).all())
        model = wide["DraftMLP"](NS(gate_up_proj=lambda x: (x, None), act_fn=act, down_proj=down))
        out = model(pair)
        self.assertTrue(torch.isfinite(out).all())
        torch.testing.assert_close(out, act(pair.float()) * 4, rtol=1e-3, atol=1e-5)

    def test_install_and_audit(self):
        def norm():
            return NS(weight=torch.ones(16, dtype=torch.float16), variance_epsilon=1e-6)

        def layer():
            return NS(
                attention_conv=NS(),
                mlp_conv=NS(),
                input_layernorm=norm(),
                post_attention_layernorm=norm(),
                mlp=NS(gate_up_proj=None, act_fn=None, down_proj=None),
            )

        core = NS(layers=[layer() for _ in range(5)], norm=norm())
        first_norm = core.layers[0].input_layernorm
        wide["enable_fp32_residual"](core)
        self.assertIs(first_norm, core.layers[0].input_layernorm)
        self.assertTrue(all(item.attention_conv.fp32_output and item.mlp_conv.fp32_output for item in core.layers))
        self.assertTrue(all(isinstance(item.input_layernorm, wide["DraftResidualNorm"]) for item in core.layers[1:]))
        tracer = audit["DraftPrecisionAudit"].__new__(audit["DraftPrecisionAudit"])
        tracer.width, tracer.buffers = 8, {}
        core.norm.register_forward_hook(tracer._norm_hook(None, "4.mlp"))
        x = torch.full((8, 16), 110000.0)
        core.norm(x, x)
        x.zero_()
        self.assertTrue((tracer.buffers["4.mlp_out"] == 110000).all())
        self.assertTrue((tracer.buffers["4.mlp_sum"] == 220000).all())

    def test_handoff(self):
        ids = torch.arange(112).reshape(7, 16) + 124160
        chosen = ids[:, 1]
        data = dict(anchor=248077, selected=chosen, ids=ids, edge=torch.arange(16).eq(1).float())
        inputs = torch.tensor([248077, *chosen])
        target = torch.tensor([*chosen, 2])
        for n in range(8):
            winners = target.clone()
            if n < 7:
                winners[n] -= 1
            sampled = handoff["uniform_greedy_verify"](winners[None], chosen[None], torch.arange(8))[0]
            result = audit["check_verify"](data, inputs, chosen, winners, sampled)
            self.assertEqual(result["accepted"], n)
            self.assertTrue(result["sampler_ok"] and result["input_ok"] and result["selector_ok"])
            self.assertTrue(result["first_topk"])
            self.assertEqual(result["first_top1"], n == 0)
            self.assertEqual(result["first_selected"], n > 0)
        result = audit["check_verify"](data, inputs.roll(1), chosen.roll(1), target, target)
        self.assertFalse(result["draft_ok"] or result["anchor_ok"] or result["sampler_ok"] or result["input_ok"])

    def test_conv(self):
        x = torch.randn(8, 64)
        delta = torch.randn(8, 2, 4)
        kernel = torch.randn(2, 64)
        torch.testing.assert_close(audit["_conv"](x, delta, kernel), handoff["grouped_draft_conv"](x, delta, kernel, 8))

    def test_kv_and_replay(self):
        group = NS(window=2048, page_size=128, null_pages=6)
        pages = torch.arange(32) + 30
        pos = torch.arange(3581, 3589)
        target_pos = torch.arange(3579, 3587)
        context = torch.full((1, 2, 8), -1)
        context[0, 0, :2] = target_pos[:2]
        context[0, 1, :2] = target_pos[:2] + 30 * 128
        start = (3581 - 2047) // 128
        attn = NS(block_tables=pages[None, start:].clone(), seq_lens=torch.tensor([3589 - start * 128]))
        metadata = NS(slot_mapping=pos + 30 * 128, dflash_splitfuse=attn)

        class Layer(torch.nn.Module):
            def forward(self, positions, hidden_states):
                return hidden_states

        layer = Layer()
        layer.self_attn = Layer()
        layer.mlp = torch.nn.Identity()
        layer.input_layernorm = torch.nn.Identity()
        layer.post_attention_layernorm = torch.nn.Identity()
        core = NS(
            mask_token_id=248077,
            fc=torch.nn.Identity(),
            hidden_norm=torch.nn.Identity(),
            norm=torch.nn.Identity(),
            layers=[layer],
        )
        runner = NS(input_batch=NS(req_ids=["fake"]), input_ids=NS(gpu=torch.arange(8)))
        proposer = NS(
            _groups=[group],
            _context_out=context.clone(),
            _buffers=lambda rows: ([metadata],),
            _host_tables=lambda rows: [pages[None]],
            _full_inputs=lambda rows: NS(context=context),
            query_width=8,
            vllm_config=NS(model_config=NS(model="target")),
            speculative_config=NS(draft_model_config=NS(model="draft")),
            model=NS(model=core),
            positions=pos,
            input_ids=torch.tensor([2] + [248077] * 7),
            runner=runner,
            max_model_len=4200,
        )
        self.assertTrue(all(audit["check_pages"](proposer, pos, target_pos, False).values()))
        tracer = audit["DraftPrecisionAudit"](proposer)
        hidden = torch.randn(8, 32)
        layer(positions=pos, hidden_states=hidden)
        layer.self_attn(positions=pos, hidden_states=hidden)
        layer.mlp(hidden)
        core.hidden_norm(core.fc(hidden))
        ids = torch.arange(112).reshape(1, 7, 16)
        tracer.candidates(hidden, ids, torch.randn(7, 16), torch.randn(1, 7, 16, 16))
        selected = ids[:, :, 0].clone()
        runner.input_ids.gpu[0] = 2
        runner.input_ids.gpu[1:] = selected[0]
        with patch.dict(tracer.verify.__globals__, {"_emit": lambda **fields: None}):
            tracer.proposal(proposer, "FULL", hidden, target_pos, selected, True)
            selected.fill_(99)
            self.assertTrue(torch.equal(tracer.previous["selected"], ids[0, :, 0]))
            tracer.verify(
                runner,
                NS(num_draft_tokens=[7], draft_token_ids=ids[0, :, 0]),
                torch.arange(8),
                torch.tensor([[0, 1, -1, -1, -1, -1, -1, -1]]),
            )
            self.assertEqual(tracer.totals["accepted"], 1)
            self.assertEqual(tracer.totals["sampler_ok"], 1)
            self.assertEqual(tracer.totals["input_ok"], 1)
        attn.block_tables[0, 0] += 1
        context[0, 1, 3] = 1
        flags = audit["check_pages"](proposer, pos, target_pos, True)
        self.assertFalse(flags["kv_table_ok"] or flags["rejected_masked"])

    def test_real_file_contract(self):
        try:
            from safetensors.torch import save_file
        except ImportError:
            self.skipTest("safetensors unavailable")
        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            gen = torch.Generator().manual_seed(19)

            def matrix(*shape):
                return (torch.randn(*shape, generator=gen) * 0.1).bfloat16()

            vocab = 248320
            target = {
                "model.language_model.embed_tokens.weight": matrix(vocab, 32),
                "lm_head.weight": matrix(vocab, 32),
            }
            save_file(target, root / "head.safetensors")
            (root / "quant_model_weights.safetensors.index.json").write_text(
                json.dumps({"weight_map": dict.fromkeys(target, "head.safetensors")})
            )
            for causal, mask in ((True, 248077), (False, 248044)):
                config = {"num_hidden_layers": 5, "head_dim": 8}
                if causal:
                    config["is_causal"] = True
                else:
                    config = {"transformer_layer_config": config, "sliding_window_non_causal": True}
                (root / "config.json").write_text(json.dumps(config))
                weights = {
                    "fc.weight": matrix(32, 160),
                    "hidden_norm.weight": torch.ones(32),
                    "norm.weight": torch.ones(32),
                }
                for i in range(5):
                    layer = {}
                    for side in ("mlp", "attention"):
                        layer[side + "_conv.kernel_projection.weight"] = matrix(8, 32)
                        layer[side + "_conv.base_kernel"] = matrix(2, 2, 32)
                    for name in ("input_layernorm", "post_attention_layernorm"):
                        layer[name + ".weight"] = torch.ones(32)
                    for name in ("q", "k"):
                        layer[f"self_attn.{name}_norm.weight"] = torch.ones(8)
                    for name, dim in (("q", 32), ("k", 16), ("v", 16), ("o", 32)):
                        layer[f"self_attn.{name}_proj.weight"] = matrix(dim, 32)
                    for name in ("gate", "up", "down"):
                        layer[f"mlp.{name}_proj.weight"] = matrix(32, 32)
                    weights.update({f"layers.{i}.{name}": v for name, v in layer.items()})
                weights["candidate_selector.hidden_projection.weight"] = matrix(4, 32)
                for name in ("predecessor", "successor"):
                    weights["candidate_selector." + name + "_codebook"] = matrix(vocab, 4)
                save_file(weights, root / "model.safetensors")
                q = torch.tensor([127000] + [mask] * 7, dtype=torch.int32)
                context = matrix(19, 160).float()

                def w(name, weights=weights):
                    return weights[name].float()

                embed = target["model.language_model.embed_tokens.weight"][q].float()
                stages = audit["dense_draft"](w, context, embed, depth=5, head_dim=8, causal=causal)
                modified = embed.clone()
                modified[-1] *= -1
                altered = audit["dense_draft"](w, context, modified, depth=5, head_dim=8, causal=causal)
                self.assertEqual(torch.equal(stages["hidden"][0], altered["hidden"][0]), causal)
                hidden = stages["hidden"][1:]
                unary, ids = (hidden @ target["lm_head.weight"].float().T).topk(16)
                scores = handoff["score_selector_edges"](
                    w("candidate_selector.predecessor_codebook"),
                    w("candidate_selector.successor_codebook"),
                    ids[None],
                    unary[None],
                    (hidden @ w("candidate_selector.hidden_projection.weight").T)[None],
                    q[:1],
                )
                stages.update(unary=unary, ids=ids, edge=scores[0, 0, 0])
                stages["2.attention"] = torch.zeros_like(embed)
                stages["2.mlp_out"] = torch.full_like(embed, torch.inf)
                stages["2.mlp_sum"] = torch.full_like(embed, 65504)
                result = audit["_check_reference"](root, root, context, q, stages)
                json.dumps(result, allow_nan=False)
                self.assertIsNone(result["peak_device_cpu"]["2.mlp_out"][0])
                self.assertEqual(result["peak_device_cpu"]["2.mlp_sum"][0], 65504)
                self.assertEqual(result["head_topk_overlap"], 16)
                self.assertLess(result["edge_rel_l2"], 1e-5)
                self.assertLess(result["head_rel_l2"], 1e-5)
                self.assertEqual(result["stage_rel_l2"]["2.attention"], 1)
                self.assertEqual(result["stage_rel_l2"]["hidden"], 0)
