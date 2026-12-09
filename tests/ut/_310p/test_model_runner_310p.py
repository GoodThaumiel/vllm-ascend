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
# This file is a part of the vllm-ascend project.
#

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
from vllm.config import CUDAGraphMode
from vllm.v1.kv_cache_interface import AttentionSpec, MambaSpec

from tests.ut.base import TestBase
from vllm_ascend._310p.model_runner_310p import _DEVICE_DRAFT_PLACEHOLDER, _ResidentDraftBatch, NPUModelRunner310
from vllm_ascend.attention.attention_v1 import AscendAttentionState
from vllm_ascend.compilation.acl_graph import ACLGraphWrapper


def _prepare_inputs_source() -> str:
    source_path = Path(__file__).resolve().parents[3] / "vllm_ascend" / "_310p" / "model_runner_310p.py"
    source = source_path.read_text(encoding="utf-8")
    start = source.index("    def _prepare_inputs(")
    end = source.index("    @torch.inference_mode()", start)
    return source[start:end]


def test_prepare_inputs_keeps_aclgraph_metadata_on_cpu() -> None:
    source = _prepare_inputs_source()

    assert "block_table.compute_slot_mapping(" in source
    assert "req_indices," in source
    assert "positions_np[:total_num_scheduled_tokens]" in source

    assert "self.input_batch.block_table.compute_slot_mapping(" not in source
    assert "query_start_loc.gpu[: num_reqs + 1]" not in source
    assert "req_indices_gpu" not in source
    assert "self.num_computed_tokens[req_indices_gpu]" not in source

    assert "self.positions[:total_num_scheduled_tokens].copy_(" in source
    assert "self._positions_cpu_buf[:total_num_scheduled_tokens]" in source
    assert "self.seq_lens[:num_reqs].copy_(" in source
    assert "self.optimistic_seq_lens_cpu[:num_reqs]" in source
    assert "self._sync_num_accepted_tokens(" in source
    assert "self.input_batch.num_accepted_tokens_cpu[" not in source


def test_model_forward_updates_mtp_full_graph_params_before_replay() -> None:
    runner = object.__new__(NPUModelRunner310)
    runner.uses_mrope = False
    runner.enable_enpu = False
    runner.speculative_config = SimpleNamespace(method="mtp")
    runner._dflash_trace_step = 0
    runner._dflash_trace_limit = 0
    runner.update_stream = MagicMock()
    runner._all_gather_hidden_states_and_aux = MagicMock()

    calls = []

    def fake_update(*args):
        calls.append("update")

    def fake_model(**kwargs):
        assert "is_dummy_run" not in kwargs
        calls.append("model")
        return torch.ones(1)

    runner.model = fake_model
    runner._update_full_graph_params_if_needed = fake_update
    forward_context = SimpleNamespace(
        cudagraph_runtime_mode=CUDAGraphMode.FULL,
        capturing=False,
    )

    with patch(
        "vllm_ascend._310p.model_runner_310p.get_forward_context",
        return_value=forward_context,
    ):
        hidden_states = runner._model_forward(
            8,
            input_ids=torch.tensor([1]),
            positions=torch.tensor([0]),
        )

    assert calls == ["update", "model"]
    torch.testing.assert_close(hidden_states, torch.ones(1))


@pytest.mark.parametrize(
    ("runtime_mode", "is_profile"),
    [(CUDAGraphMode.NONE, True), (CUDAGraphMode.NONE, False), (CUDAGraphMode.FULL, False)],
)
def test_dflash_target_bypasses_dynamo_but_preserves_aclgraph(runtime_mode, is_profile) -> None:
    runner = object.__new__(NPUModelRunner310)
    runner.uses_mrope = False
    runner.enable_enpu = False
    runner.speculative_config = SimpleNamespace(method="dflash")
    runner.compilation_config = SimpleNamespace(cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY)
    runner._dflash_trace_step = 0
    runner._dflash_trace_limit = 0
    runner._update_full_graph_params_if_needed = MagicMock()

    descriptor = object()
    forward_context = SimpleNamespace(
        cudagraph_runtime_mode=runtime_mode,
        in_profile_run=is_profile,
        capturing=runtime_mode == CUDAGraphMode.FULL,
        batch_descriptor=descriptor,
        skip_compiled=False,
    )

    def fake_model(**kwargs):
        assert forward_context.skip_compiled
        assert forward_context.cudagraph_runtime_mode == runtime_mode
        assert forward_context.batch_descriptor is descriptor
        return torch.ones(1)

    runner.model = MagicMock(spec=ACLGraphWrapper, side_effect=fake_model)
    runner.model.concrete_aclgraph_entries = {}
    with patch("vllm_ascend._310p.model_runner_310p.get_forward_context", return_value=forward_context):
        hidden_states = runner._model_forward(6)

    runner.model.assert_called_once()
    torch.testing.assert_close(hidden_states, torch.ones(1))


def test_dflash_uniform_spec_metadata_keeps_indices_and_reads_new_drafts() -> None:
    runner = object.__new__(NPUModelRunner310)
    runner._dflash_target_handoff = True
    runner._dflash_spec_indices = None
    runner.speculative_config = SimpleNamespace(method="dflash")
    runner.use_async_scheduling = False
    runner.num_spec_tokens = 3
    runner.max_num_reqs = 4
    runner.device = torch.device("cpu")
    runner.input_ids = SimpleNamespace(gpu=torch.arange(16, dtype=torch.int32))
    metadata = runner._calc_spec_decode_metadata(np.array([3, 3]), np.array([4, 8]))
    torch.testing.assert_close(metadata.draft_token_ids, torch.tensor([1, 2, 3, 5, 6, 7], dtype=torch.int32))
    torch.testing.assert_close(metadata.cu_num_draft_tokens, torch.tensor([3, 6], dtype=torch.int32))
    torch.testing.assert_close(metadata.bonus_logits_indices, torch.tensor([3, 7], dtype=torch.int32))
    torch.testing.assert_close(metadata.target_logits_indices, torch.tensor([0, 1, 2, 4, 5, 6], dtype=torch.int32))

    runner.input_ids.gpu.add_(100)
    next_metadata = runner._calc_spec_decode_metadata(np.array([3]), np.array([4]))
    assert next_metadata.logits_indices.data_ptr() == metadata.logits_indices.data_ptr()
    torch.testing.assert_close(next_metadata.draft_token_ids, torch.tensor([101, 102, 103], dtype=torch.int32))
    with patch("vllm_ascend.worker.model_runner_v1.NPUModelRunner._calc_spec_decode_metadata") as parent:
        runner._calc_spec_decode_metadata(np.array([3, 2]), np.array([4, 7]))
        parent.assert_called_once()


def test_replay_align_uses_the_host_sample_snapshot_for_accepted_counts() -> None:
    runner = object.__new__(NPUModelRunner310)
    runner._dflash_target_handoff = True
    runner._accepted_tokens_ready_on_host = False
    runner._replayssm_sd_ring_slots = object()
    runner.cache_config = SimpleNamespace(mamba_cache_mode="align")
    runner.use_async_scheduling = False
    runner.num_accepted_tokens_event = MagicMock()
    runner.input_batch = SimpleNamespace(num_accepted_tokens_cpu=np.ones(3, dtype=np.int32))

    sampled = torch.tensor([[7, -1, -1], [0, 9, 11]], dtype=torch.int32)
    assert runner._publish_accepted_tokens_from_host(sampled)
    np.testing.assert_array_equal(runner.input_batch.num_accepted_tokens_cpu, [1, 3, 1])
    runner._wait_num_accepted_tokens()
    runner.num_accepted_tokens_event.synchronize.assert_not_called()

    runner._accepted_tokens_ready_on_host = False
    runner._wait_num_accepted_tokens()
    runner.num_accepted_tokens_event.synchronize.assert_called_once()
    runner.cache_config.mamba_cache_mode = "none"
    assert not runner._publish_accepted_tokens_from_host(sampled)


def test_dflash_device_drafts_survive_reordering_truncation_and_defer() -> None:
    runner = object.__new__(NPUModelRunner310)
    runner._keep_dflash_drafts_on_device = True
    runner.num_spec_tokens = 3
    runner.device = torch.device("cpu")
    runner.pin_memory = False
    runner._dflash_trace_limit = 0
    runner._dflash_trace_step = 0
    runner.input_batch = SimpleNamespace(
        req_id_to_index={"c": 0, "a": 1},
        spec_token_ids=[[-3, -3, -3], [-3]],
        num_tokens_no_spec=[0, 0],
        token_ids_cpu=np.zeros((2, 8), dtype=np.int32),
    )
    runner.input_ids = SimpleNamespace(gpu=torch.tensor([22, -3, -3, -3, 10, -3], dtype=torch.int32))
    token_ids = torch.tensor([[11, 12, 13], [17, 18, 19], [23, 24, 25]], dtype=torch.int32)
    batch = _ResidentDraftBatch(token_ids, ["a", "b", "c"])
    runner._resident_dflash_drafts = {req: (batch, row) for row, req in enumerate(batch.req_ids)}
    runner._consumed_dflash_drafts = {}
    runner._drafts_pending_readback = batch
    runner.draft_token_ids_event = MagicMock()
    runner.draft_token_ids_cpu = token_ids.clone()
    runner.drafter = SimpleNamespace(validate_draft_token_ids=MagicMock())

    marker = _DEVICE_DRAFT_PLACEHOLDER
    reserved = runner.take_draft_token_ids()
    assert reserved.draft_token_ids == [[marker] * 3] * 3
    runner.draft_token_ids_event.synchronize.assert_not_called()
    runner._stage_resident_dflash_drafts(
        SimpleNamespace(scheduled_spec_decode_tokens={"c": [marker] * 3, "a": [marker]}), np.array([4, 6])
    )
    torch.testing.assert_close(runner.input_ids.gpu, torch.tensor([22, 23, 24, 25, 10, 11], dtype=torch.int32))
    assert list(runner._resident_dflash_drafts) == ["b"]
    runner._read_back_consumed_dflash_drafts()
    assert runner.input_batch.spec_token_ids == [[23, 24, 25], [11]]
    runner.draft_token_ids_event.synchronize.assert_called_once()
    runner.drafter.validate_draft_token_ids.assert_called_once_with(token_ids.tolist())
    assert runner._resident_dflash_drafts["b"][0].host_ids[1] == [17, 18, 19]


def test_310p_runner_does_not_advertise_standardized_shared_kv_backing() -> None:
    assert NPUModelRunner310.supports_standardized_shared_kv_backing is False


def test_graph_dispatch_does_not_treat_later_prefill_chunk_as_decode() -> None:
    runner = object.__new__(NPUModelRunner310)
    runner.input_batch = SimpleNamespace(
        num_computed_tokens_cpu=np.array([8], dtype=np.int32),
        num_prompt_tokens=np.array([16], dtype=np.int32),
    )
    runner.attn_state = AscendAttentionState.DecodeOnly
    runner.speculative_config = None

    with patch(
        "vllm_ascend.worker.model_runner_v1.NPUModelRunner._determine_batch_execution_and_padding",
        return_value="dispatch-result",
    ) as parent_dispatch:
        result = runner._determine_batch_execution_and_padding(
            num_tokens=1,
            num_reqs=1,
            num_scheduled_tokens_np=np.array([1], dtype=np.int32),
            max_num_scheduled_tokens=1,
            use_cascade_attn=False,
        )

    assert result == "dispatch-result"
    assert parent_dispatch.call_args.kwargs["force_uniform_decode"] is None


def test_spec_dummy_dispatch_uses_capture_state_before_building_metadata() -> None:
    runner = object.__new__(NPUModelRunner310)
    runner.input_batch = SimpleNamespace(
        num_computed_tokens_cpu=np.zeros(2, dtype=np.int32),
        num_prompt_tokens=np.zeros(2, dtype=np.int32),
    )
    runner.speculative_config = SimpleNamespace(method="mtp")
    runner.uniform_decode_query_len = 4
    runner.attn_state = AscendAttentionState.ChunkedPrefill
    runner._spec_dummy_capture = True
    runner._replayssm_sd_ring_slots = None

    with patch(
        "vllm_ascend.worker.model_runner_v1.NPUModelRunner._determine_batch_execution_and_padding",
    ) as dispatch:
        runner._determine_batch_execution_and_padding(
            num_tokens=8,
            num_reqs=2,
            num_scheduled_tokens_np=np.full(2, 4, dtype=np.int32),
            max_num_scheduled_tokens=4,
            use_cascade_attn=False,
            force_uniform_decode=True,
        )

    assert dispatch.call_args.kwargs["force_eager"] is False


class TestNPUModelRunner310(TestBase):
    def test_may_reinitialize_input_batch_expands_prefix_mamba_block_table(self):
        runner = object.__new__(NPUModelRunner310)
        runner.max_num_reqs = 8
        runner.max_model_len = 512
        runner.max_encoder_len = 0
        runner.max_num_tokens = 1024
        runner.device = torch.device("cpu")
        runner.pin_memory = False
        runner.is_pooling_model = False
        runner.model_config = SimpleNamespace(max_model_len=512, get_vocab_size=lambda: 32000)
        runner.block_size = 128
        runner.cache_config = SimpleNamespace(block_size=128, enable_prefix_caching=True, use_replayssm=False)
        runner.parallel_config = SimpleNamespace(cp_kv_cache_interleave_size=4)
        runner.vllm_config = SimpleNamespace(speculative_config=None)
        runner.offload_config = SimpleNamespace(uva=SimpleNamespace(cpu_offload_gb=0))
        runner.input_batch = SimpleNamespace(logitsprocs=MagicMock())
        attention_backend = SimpleNamespace(get_supported_kernel_block_sizes=lambda: [128, 64])
        runner.attn_groups = [[SimpleNamespace(backend=attention_backend)]]

        attention_spec = AttentionSpec(
            block_size=128,
            num_kv_heads=2,
            head_size=64,
            dtype=torch.float16,
        )
        mamba_spec = MambaSpec(
            block_size=128,
            shapes=((16,),),
            dtypes=(torch.float16,),
            mamba_cache_mode="align",
            num_speculative_blocks=2,
        )
        kv_cache_config = SimpleNamespace(
            kv_cache_groups=[
                SimpleNamespace(kv_cache_spec=attention_spec),
                SimpleNamespace(kv_cache_spec=mamba_spec),
            ]
        )

        with (
            patch("vllm_ascend._310p.model_runner_310p.NPUInputBatch") as mock_input_batch,
            patch(
                "vllm_ascend._310p.model_runner_310p.get_decode_context_model_parallel_world_size",
                return_value=1,
            ),
        ):
            runner.may_reinitialize_input_batch(kv_cache_config)

        kwargs = mock_input_batch.call_args.kwargs
        self.assertEqual(kwargs["block_sizes"], [128, 128])
        self.assertEqual(kwargs["kernel_block_sizes"], [[128, 64], [0]])
        self.assertEqual(kwargs["max_num_blocks_per_req"], [4, 6])
        self.assertIs(kwargs["kv_cache_groups"], kv_cache_config.kv_cache_groups)
        self.assertEqual(kwargs["cp_kv_cache_interleave_size"], 4)


@pytest.mark.parametrize(
    ("physical_block_size", "head_size", "expected_kernel_sizes"),
    [(64, 128, [64]), (128, 128, [128, 64]), (128, 256, [64]), (256, 128, [128, 64])],
)
def test_attention_kernel_blocks_match_input_batch_and_cache_shape(
    physical_block_size, head_size, expected_kernel_sizes
) -> None:
    runner = object.__new__(NPUModelRunner310)
    runner.max_num_reqs = 8
    runner.max_model_len = 512
    runner.max_encoder_len = 0
    runner.max_num_tokens = 1024
    runner.device = torch.device("cpu")
    runner.pin_memory = False
    runner.is_pooling_model = False
    runner.model_config = SimpleNamespace(get_vocab_size=lambda: 32000)
    runner.block_size = 128
    runner.cache_config = SimpleNamespace(block_size=128, enable_prefix_caching=False, use_replayssm=False)
    runner.parallel_config = SimpleNamespace(cp_kv_cache_interleave_size=1)
    runner.vllm_config = SimpleNamespace(speculative_config=None)
    runner.offload_config = SimpleNamespace(uva=SimpleNamespace(cpu_offload_gb=0))
    runner.input_batch = SimpleNamespace(logitsprocs=MagicMock())
    runner.attn_backend = MagicMock()
    runner.attn_backend.get_supported_kernel_block_sizes.return_value = [128, 64]
    runner.attn_backend.get_kv_cache_shape.side_effect = lambda n, b, h, d: (2, n, h * d // 16, b, 16)
    runner.attn_groups = [[SimpleNamespace(backend=runner.attn_backend)]]
    runner.runner_only_attn_layers = set()
    runner._acl_format = 0
    spec = AttentionSpec(block_size=physical_block_size, num_kv_heads=2, head_size=head_size, dtype=torch.float16)
    cache_tensor = SimpleNamespace(size=4 * spec.page_size_bytes)
    cache_config = SimpleNamespace(
        num_blocks=4,
        kv_cache_groups=[SimpleNamespace(kv_cache_spec=spec, layer_names=["model.attn"])],
        kv_cache_tensors=[cache_tensor],
    )
    with (
        patch("vllm_ascend._310p.model_runner_310p.NPUInputBatch") as input_batch,
        patch("vllm_ascend._310p.model_runner_310p.get_decode_context_model_parallel_world_size", return_value=1),
    ):
        runner.may_reinitialize_input_batch(cache_config)
    assert input_batch.call_args.kwargs["kernel_block_sizes"] == [expected_kernel_sizes]
    assert input_batch.call_args.kwargs["block_sizes"] == [physical_block_size]
    # The parent input batch now takes only the first candidate for each group.
    assert physical_block_size % expected_kernel_sizes[0] == 0

    with (
        patch("vllm_ascend._310p.model_runner_310p.get_kv_cache_tensor_layers", return_value=["model.attn"]),
        patch("vllm_ascend._310p.model_runner_310p.torch_npu.empty_with_format", create=True) as allocate,
    ):
        caches = runner._allocate_kv_cache_tensors(cache_config)
    kernel_size = expected_kernel_sizes[0]
    runner.attn_backend.get_kv_cache_shape.assert_called_once_with(
        4 * physical_block_size // kernel_size, kernel_size, 2, head_size
    )
    assert allocate.call_count == 2
    assert allocate.call_args.kwargs["size"] == (
        4 * physical_block_size // kernel_size,
        2 * head_size // 16,
        kernel_size,
        16,
    )
    assert set(caches) == {"model.attn"}
