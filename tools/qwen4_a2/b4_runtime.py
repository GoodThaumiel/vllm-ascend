# SPDX-License-Identifier: Apache-2.0
"""Opt-in B4 MRV2 decode adapter. Keep native postprocessing and request state ownership."""

from contextlib import contextmanager
from functools import wraps

import numpy as np
import torch
from b4_contract import DRAFT, DRAFT_V3, VOCAB, geometry, library
from qsa_fast import DecodeMetadata
from qsa_serve import PackWideWorker
from vllm.distributed import get_tp_group, tensor_model_parallel_all_gather
from vllm.v1.worker.gpu.sample.output import SamplerOutput

from vllm_ascend.worker.v2 import model_runner as mr


@contextmanager
def draft_capture(runner, rank, widths=DRAFT):
    """Specialize only the two one-token draft graphs. Do not change eager or target warmup."""
    from vllm.models.qwen4_exp.common import qsa_indexer as qsa

    from vllm_ascend.worker.v2.spec_decode.mtp.speculator import AscendMTPSpeculator

    spec = runner.speculator
    if (
        type(spec) is not AscendMTPSpeculator
        or spec.method != "mtp"
        or spec.num_speculative_steps != 3
        or spec.dcp_size != 1
        or spec.draft_logits is not None
        or spec.acceptance_estimator is not None
        or "_build_attn_metadata" in vars(spec)
        or qsa.build_qsa_metadata is not qsa._build_qsa_metadata_torch
    ):
        raise RuntimeError("Unexpected B4 MTP3 runner. Check the pinned core and MTP configuration")
    original = spec._build_attn_metadata
    old = qsa.build_qsa_metadata
    fast = DecodeMetadata(old, wide=True)
    captured = set()

    @wraps(original)
    def observe(num_reqs, batch_desc, query_start_loc_np, seq_lens_cpu_upper_bound, step, *a, **kw):
        args = (num_reqs, batch_desc, query_start_loc_np, seq_lens_cpu_upper_bound, step, *a)
        if step not in (1, 2) or not torch.npu.is_current_stream_capturing():
            return original(*args, **kw)
        if qsa.build_qsa_metadata is not old or not spec.model.is_draft_model or spec.model.is_draft_model_prefill:
            raise RuntimeError("Unexpected B4 capture scope")

        def apply(meta, req, pos, vis, slots, **extra):
            ring = bool(extra.get("circular_buffer_size", 0))
            n = meta.num_reqs
            if (
                n not in widths
                or n != meta.num_actual_tokens
                or slots.numel() != 16384
                or (not ring and extra["compress_ratio"] != 4)
                or int(meta.query_start_loc_cpu[-1]) != n
            ):
                return old(meta, req, pos, vis, slots, **extra)
            key = "ring" if ring else "compressed"
            count = fast.stats[key]
            out = fast(meta, req, pos, vis, slots, **extra)
            if fast.stats[key] > count:
                captured.add((step, n, key))
            return out

        qsa.build_qsa_metadata = apply
        try:
            return original(*args, **kw)
        finally:
            qsa.build_qsa_metadata = old

    spec._build_attn_metadata = observe
    try:
        yield
    finally:
        del spec._build_attn_metadata
    expected = {(i, n, k) for i in (1, 2) for n in widths for k in ("ring", "compressed")}
    if captured != expected:
        raise RuntimeError(f"Incomplete B4 draft QSA capture, missing {sorted(expected - captured)}")
    print(f"B4_DRAFT_CAPTURE rank={rank} QSA={len(captured)}", flush=True)


def equal(name, actual, expected):
    if actual.dtype != expected.dtype or not torch.equal(actual, expected):
        raise RuntimeError(f"B4 MTP3 verification mismatch in {name}")


class B4Step:
    """One adapter per model runner. No request results or CPU length copies are cached."""

    def __init__(self, runner, rank, check):
        self.r = runner
        self.rank = rank
        self.verify_experts = None
        self.check = check
        self.original = runner._prepare_inputs_impl
        self.orig_sample = runner.sample
        self.ref = runner.rejection_sampler
        self.entropy = runner.ascend_config.rejection_sampler_config.enable_entropy_verify
        self.current = None
        self.prepared = self.picked = self.fallback = 0
        tp = get_tp_group()
        self.tp = tp.world_size
        self.cols, self.tiles = geometry(self.tp)
        if (
            runner.dp_size != 1
            or runner.use_pp
            or runner.pcp_manager is not None
            or runner.lora_config
            or runner.batch_sharder is not None
            or mr.lmhead_tp_enable()
            or self.ref is None
        ):
            raise RuntimeError("B4 expects standard TP, MTP3, PP1/DP1, no LoRA")
        self.skip = runner._can_skip_spec_cpu_length_sync()
        if not self.skip:
            raise RuntimeError("B4 needs MRV2 device lengths. Check the pinned core and async configuration")
        models = [
            m
            for m in runner.model.modules()
            if hasattr(m, "lm_head") and hasattr(m, "logits_processor") and hasattr(m, "get_mtp_target_hidden_states")
        ]
        if len(models) != 1:
            raise RuntimeError("B4 expected one Qwen4 target head")
        self.head = h = models[0].lm_head
        self.proc = p = models[0].logits_processor
        if not (
            h.tp_size == self.tp
            and getattr(getattr(h, "parallel_mode", None), "name", None) == "STANDARD"
            and h.shard_indices.org_vocab_start_index == tp.rank_in_group * self.cols
            and h.shard_indices.num_org_vocab_padding == 0
            and h.weight.shape == (self.cols, 2048)
            and not p.logits_as_input
            and p.soft_cap is None
            and p.scale == 1.0
            and p.org_vocab_size == VOCAB
        ):
            raise RuntimeError("B4 requires the original unpadded 248320-token head")
        print(f"B4_STEP_READY TP{self.tp} rank={rank} shard={self.cols} tiles={self.tiles} verify={check}", flush=True)

    def prepare(self, scheduler_output, batch_req_state, batch_desc):
        self.current = None
        b, d = batch_req_state, batch_desc
        if not self.eligible(b, d):
            return self.original(scheduler_output, b, d)
        if self.check:
            ref = self.original(scheduler_output, b, d)
            names = (
                "input_ids",
                "positions",
                "seq_lens",
                "is_padding",
                "expanded_idx_mapping",
                "expanded_local_pos",
                "logits_indices",
                "query_start_loc",
                "cu_num_logits",
                "idx_mapping",
                "seq_lens_cpu_upper_bound",
            )
            snap = {k: getattr(ref, k).clone() for k in names}
            cpu = ref.seq_lens_np.copy()
        batch = self.make(scheduler_output, b, d)
        if self.check:
            for k in names:
                equal(k, getattr(batch, k), snap[k])
            if not np.array_equal(cpu, batch.seq_lens_np) or ref.attn_state != batch.attn_state:
                raise RuntimeError("B4 MTP3 attention metadata mismatch")
            for k in ("query_start_loc_np", "cu_num_logits_np", "num_draft_tokens_per_req"):
                if not np.array_equal(getattr(batch, k), getattr(ref, k)):
                    raise RuntimeError(f"B4 MTP3 {k} mismatch")
        self.current = batch
        self.prepared += 1
        if self.prepared == 1:
            print(
                f"B4_INPUT_HIT rank={self.rank} requests={batch.num_reqs} padded={d.num_reqs} verify={self.check}",
                flush=True,
            )
        return batch

    def can_pick(self, b):
        s = self.ref.sampler
        rows = b.idx_mapping_np
        return (
            self.r.masked_token_ids is None
            and not b.has_structured_output_reqs
            and not s.compute_nans
            and not s.return_sampling_mask
            and s.trace_replay_state is None
            and not s.needs_logits_processing[rows].any()
            and not s.sampling_states.temperature.np[rows].any()
            and s.get_logprobs_dims(rows) is None
            and self.ref.watermark_key is None
            and self.ref.synthetic_conditional_rates is None
            and not self.ref.fly_window_size
            and not self.ref.use_block_verification
            and not self.entropy
        )

    def sample(self, hidden_states, input_batch, grammar_output):
        if self.verify_experts is not None:
            self.verify_experts()
        b = input_batch
        current = self.current
        self.current = None
        if b is not current or grammar_output is not None or not self.can_pick(b):
            if b is current:
                self.fallback += 1
                if self.fallback == 1:
                    print(f"B4_PICK_FALLBACK rank={self.rank} sampler settings", flush=True)
            return self.orig_sample(hidden_states, b, grammar_output)
        n = b.num_reqs
        logits = self.proc._get_logits(hidden_states[: 4 * n], self.head, skip_gather=True)
        if logits.shape != (4 * n, self.cols):
            raise RuntimeError("Unexpected local logits shape")
        local = torch.empty(8 * self.tiles * n, device=logits.device, dtype=torch.float32)
        torch.ops.q4_b4_step.partial(logits, local)
        pairs = tensor_model_parallel_all_gather(local, dim=0)
        out = torch.empty((n, 4), device=logits.device, dtype=torch.long)
        live = torch.empty(n, device=logits.device, dtype=torch.int32)
        reject = torch.empty_like(live)
        torch.ops.q4_b4_step.finish(pairs, b.input_ids, out, live, reject, self.tp)
        if self.check:
            ref = self.orig_sample(hidden_states, b, grammar_output)
            output, counts, rejected = ref
            equal("counts", live, counts)
            equal("rejects", reject, rejected)
            valid = torch.arange(4, device=out.device)[None, :] < live[:, None]
            equal("tokens", out, torch.where(valid, output.sampled_token_ids, 0))
        self.picked += 1
        if self.picked == 1 or (self.check and self.picked % 100 == 0):
            print(f"B4_PICK_HIT rank={self.rank} calls={self.picked} requests={n} verify={self.check}", flush=True)
        if self.check:
            return ref
        result = SamplerOutput(
            sampled_token_ids=out, num_sampled=live, num_rejected=reject, num_nans=None, logprobs_tensors=None
        )
        return result, live, reject

    def eligible(self, b, d):
        p = d.num_reqs
        n = len(b.req_ids)
        r = self.r
        return (
            not b.has_prefill
            and b.decode_graph_eligible
            and d.cg_mode == mr.CUDAGraphMode.FULL
            and d.uniform_token_count == 4
            and p is not None
            and 0 < n <= p <= 64
            and b.num_tokens == n * 4
            and d.num_tokens == p * 4
            and b.num_draft_tokens_np is not None
            and (b.num_draft_tokens_np == 3).all()
            and (b.num_scheduled_tokens == 4).all()
            and not r.use_pp
            and r.pcp_manager is None
            and r.adaptive_verification is None
            and r.model_state.num_new_sampled_tokens_per_step == 1
            and r.model_config.rswa_window is None
            and r.max_num_reqs == 64
            and b.idx_mapping_np.dtype == np.int64
            and r.req_states.draft_tokens.shape == (64, 3)
            and r.req_states.last_sampled_tokens.numel() == 64
            and b.idx_mapping_np.min() >= 0
            and b.idx_mapping_np.max() < 64
        )

    def make(self, sched, b, d):
        r = self.r
        r._check_finegrained_tp_graph_step(d.cg_mode)
        n, p = len(b.req_ids), d.num_reqs
        m, mp = n * 4, p * 4
        z, s = r.input_buffers, r.req_states
        rows = b.idx_mapping_np
        base = s.num_computed_tokens_np[rows]
        upper = np.zeros(p, dtype=np.int32)
        np.add(base, 4, out=upper[:n])
        z.seq_lens_np[:n] = upper[:n]
        z.seq_lens_np[n:] = 0
        state = mr.build_attn_state(
            r.vllm_config,
            z.seq_lens_np,
            n,
            b.num_scheduled_tokens,
            b.num_scheduled_tokens - b.num_draft_tokens_np,
            kv_cache_config=r.kv_cache_config,
        )
        idx = mr.async_copy_to_gpu(rows, device=r.device)
        exp = idx.new_empty(m)
        local = z.input_ids.new_empty(m)
        logits = idx.new_empty(m)
        torch.ops.q4_b4_step.prepare(
            idx,
            s.num_computed_tokens.gpu,
            s.last_sampled_tokens,
            s.draft_tokens,
            z.input_ids,
            z.positions,
            z.seq_lens,
            z.is_padding,
            exp,
            local,
            logits,
            z.query_start_loc,
            p,
        )
        r.eplb.set_batch_phase(False)
        q = np.arange(0, mp + 1, 4, dtype=np.int32)
        batch = mr.AscendInputBatch(
            req_ids=b.req_ids,
            num_reqs=n,
            num_reqs_after_padding=p,
            idx_mapping=idx,
            idx_mapping_np=rows,
            expanded_idx_mapping=exp,
            expanded_local_pos=local,
            num_scheduled_tokens=b.num_scheduled_tokens,
            num_tokens=m,
            num_tokens_after_padding=mp,
            num_draft_tokens=n * 3,
            num_draft_tokens_per_req=b.num_draft_tokens_np,
            num_admitted_draft_tokens=None,
            query_start_loc=z.query_start_loc[: p + 1],
            query_start_loc_np=q,
            seq_lens=z.seq_lens[:p],
            seq_lens_cpu_upper_bound=torch.from_numpy(upper),
            dcp_local_seq_lens=None,
            num_computed_tokens_np=base,
            prefill_len_np=b.prefill_len_np,
            num_computed_prefill_tokens_np=b.num_computed_prefill_tokens_np,
            is_prefilling_np=b.is_prefilling_np,
            has_prefill=False,
            decode_graph_eligible=b.decode_graph_eligible,
            prefill_runs_as_decode_np=b.prefill_runs_as_decode_np,
            max_seq_len_np=b.max_seq_len_np,
            input_ids=z.input_ids[:mp],
            positions=z.positions[:mp],
            is_padding=z.is_padding[:mp],
            logits_indices=logits,
            cu_num_logits=z.query_start_loc[: n + 1],
            cu_num_logits_np=q[: n + 1],
            has_structured_output_reqs=sched.has_structured_output_requests,
            prompt_lens=None,
            seq_lens_np=z.seq_lens_np,
            attn_state=state,
        )
        mr.update_cos_sin(batch.positions)
        return batch


class B4Worker(PackWideWorker):
    draft_widths = DRAFT
    verify_step = False

    def compile_or_warm_up_model(self):
        torch.ops.load_library(str(library()))
        with draft_capture(self.model_runner, self.rank, self.draft_widths):
            result = super().compile_or_warm_up_model()
        self.b4step = B4Step(self.model_runner, self.rank, self.verify_step)
        self.model_runner._prepare_inputs_impl = self.b4step.prepare
        self.model_runner.sample = self.b4step.sample
        return result

    def b4_counters(self):
        step = self.b4step
        return dict(
            rank=self.rank,
            tp=step.tp,
            prepared=step.prepared,
            picked=step.picked,
            sampler_fallback=step.fallback,
            verify=step.check,
        )


class B4VerifyWorker(B4Worker):
    verify_step = True


class B4V3NativeWorker(B4Worker):
    draft_widths = DRAFT_V3

    def compile_or_warm_up_model(self):
        from b4_graph import attach

        result = super().compile_or_warm_up_model()
        attach(self.model_runner.cudagraph_manager)
        attach(self.model_runner.speculator.prefill_cudagraph_manager, draft=True)
        return result


class B4V3NativeVerifyWorker(B4V3NativeWorker):
    verify_step = True


class B4V3Worker(B4V3NativeWorker):
    def compile_or_warm_up_model(self):
        from b4_experts import Capture

        self.experts = Capture(self.model_runner, self.rank, self.verify_step)
        with self.experts.during():
            result = super().compile_or_warm_up_model()
        if self.experts.errors is not None:
            self.b4step.verify_experts = self.experts.check
        return result


class B4V3VerifyWorker(B4V3Worker):
    verify_step = True
