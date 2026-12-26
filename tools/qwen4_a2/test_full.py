# SPDX-License-Identifier: Apache-2.0
"""CPU checks for the packaged entry point and TP2 reduction ownership."""

import importlib.util
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as N
from unittest.mock import patch

import launch


def config(tp, **kw):
    return N(mode="full", tp=tp, kernel=[], model="/model", port=18791, **kw)


def worker(base=object):
    spec = importlib.util.spec_from_file_location("tp2", Path(__file__).with_name("hybrid_tp2.py"))
    mod = importlib.util.module_from_spec(spec)
    ctx = N(cudagraph_runtime_mode="none", batch_descriptor=N(num_tokens=4096))
    mocks = {
        "torch": N(compiler=N(is_compiling=lambda: False)),
        "qsa_serve": N(PackWideWorker=base),
        "vllm.config": N(CUDAGraphMode=N(NONE="none")),
        "vllm.distributed": N(
            get_tp_group=None,
            get_pcp_group=None,
            get_pp_group=None,
            tensor_model_parallel_all_reduce=lambda x: ("ar", x),
        ),
        "vllm.forward_context": N(get_forward_context=lambda: ctx, is_forward_context_available=lambda: True),
        "vllm_ascend.models.common.ops.sequence_parallel": N(
            sp_shard=lambda x: ("shard", x),
            sp_all_gather=lambda x: ("gather", x),
            sp_reduce_scatter=lambda x: ("rs", x),
        ),
    }
    with patch.dict(sys.modules, mocks):
        spec.loader.exec_module(mod)
    return mod, ctx


class Bundle(unittest.TestCase):
    def test_full(self):
        for tp in (2, 4, 8):
            cmd = launch.command(config(tp))
            self.assertEqual(cmd.count("--worker-cls"), 1)
            self.assertIn("hybrid_tp2.HybridWorker" if tp == 2 else "qsa_serve.PackWideWorker", cmd)
            self.assertIn("prompt_window.PromptWindow", cmd)
            for arg, num in [
                ("--max-num-seqs", "64"),
                ("--max-model-len", "17408"),
                ("--max-num-batched-tokens", "16384"),
                ("--block-size", "896"),
            ]:
                self.assertEqual(cmd[cmd.index(arg) + 1], num)
            self.assertIn("--no-async-scheduling", cmd)
            grid = json.loads(cmd[cmd.index("--compilation-config") + 1])
            self.assertEqual(grid["prefill_cudagraph_capture_token_sizes"][-1], 896)
            self.assertEqual(len(grid["decode_cudagraph_capture_request_sizes"]), 38)
            self.assertEqual(grid["decode_cudagraph_capture_request_sizes"][-1], 64)

    def test_ablation(self):
        for tp in (4, 8):
            old = launch.command(config(tp, legacy_full=True))
            self.assertIn(launch.SCHEDULER, old)
            self.assertNotIn("--worker-cls", old)
            self.assertNotIn("--compilation-config", old)
            self.assertEqual(old[old.index("--max-num-seqs") + 1], "32")
            original = launch.command(config(tp, no_qsa_pack=True, stock_graph=True))
            self.assertIn("qsa_serve.WideQsaWorker", original)
            self.assertNotIn("--compilation-config", original)
            self.assertIn("qsa_serve.PackDecodeWorker", launch.command(config(tp, qsa_decode=True)))
        with self.assertRaises(ValueError):
            launch.command(config(2, legacy_full=True))

    def test_collectives(self):
        mod, ctx = worker()
        self.assertEqual(mod.shard(1), ("shard", 1))
        self.assertEqual(mod.gather(1), ("gather", 1))
        self.assertEqual(mod.reduce_rows(1), ("rs", 1))
        for mode, m in (("none", 4095), ("full", 4096), ("piecewise", 8192)):
            ctx.cudagraph_runtime_mode = mode
            ctx.batch_descriptor.num_tokens = m
            self.assertEqual(mod.shard(1), 1)
            self.assertEqual(mod.gather(1), 1)
            self.assertEqual(mod.reduce_rows(1), ("ar", 1))

    def test_ple_matches_backbone_during_warmup(self):
        class Base:
            def load_model(self):
                for _ in range(42):
                    backbone.is_hc_sequence_parallel_enabled(self.vllm_config)
                head.is_hc_sequence_parallel_enabled(self.vllm_config)

        mod, ctx = worker(Base)
        mod.get_tp_group = lambda: N(world_size=2)
        mod.get_pp_group = mod.get_pcp_group = lambda: N(world_size=1)

        def binding():
            return N(
                is_hc_sequence_parallel_enabled=None,
                sp_shard=mod.sp_shard,
                sp_all_gather=mod.sp_all_gather,
                sp_reduce_scatter=mod.sp_reduce_scatter,
            )

        backbone, head, ple, mtp = (binding() for _ in range(4))
        mtp.upstream_mtp = head
        mocks = {
            "vllm_ascend.device.hardware_profile": N(
                HardwareCapability=N(QWEN4EXP_TP2_TRIAL=1),
                get_current_hardware_profile=lambda: N(supports=lambda cap: cap == 1),
            ),
            "vllm_ascend.models.qwen4_exp": N(mtp=mtp),
            "vllm_ascend.models.qwen4_exp.model": N(upstream_model=backbone, upstream_ple=ple),
            "vllm_ascend.ops.fused_moe.fused_moe": N(AscendMoERunner=object),
        }
        instance = mod.HybridWorker()
        instance.rank = 0
        instance.model_runner = N(model=N(modules=lambda: []))
        instance.vllm_config = N(
            parallel_config=N(
                tensor_parallel_size=2,
                pipeline_parallel_size=1,
                data_parallel_size=1,
                enable_expert_parallel=False,
                use_sequence_parallel_moe=False,
                enable_hc_sp=False,
            )
        )
        with patch.dict(sys.modules, mocks), patch.object(mod, "bind_reducers"):
            instance.load_model()
        ctx.batch_descriptor.num_tokens = 16384
        for compiling, expected in [(True, "ar"), (False, "rs")]:
            mod.torch.compiler.is_compiling = lambda compiling=compiling: compiling
            for layer in (backbone, ple):
                self.assertEqual(layer.sp_reduce_scatter(1), (expected, 1))
        self.assertIsNone(backbone.is_hc_sequence_parallel_enabled)
        self.assertIsNone(head.is_hc_sequence_parallel_enabled)

    def test_validate_before_mark(self):
        mod, _ = worker()

        def runner():
            return N(
                moe_config=N(tp_size=2, skip_final_all_reduce=True, is_sequence_parallel=False),
                _get_shared_expert_parallel_mode=lambda: N(name="TENSOR_PARALLEL"),
                _should_reduce_routed_before_combine=lambda: False,
            )

        rows = [runner() for _ in range(40)]
        for key, v in [("tp_size", 4), ("is_sequence_parallel", True), ("skip_final_all_reduce", False)]:
            with patch.object(rows[-1].moe_config, key, v), self.assertRaises(RuntimeError):
                mod.bind_reducers(rows)
            self.assertFalse(any(hasattr(r, "_q4_hybrid_caller_reduces") for r in rows))
        mod.bind_reducers(rows)
        self.assertTrue(all(r._q4_hybrid_caller_reduces for r in rows))
