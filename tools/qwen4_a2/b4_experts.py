# SPDX-License-Identifier: Apache-2.0
"""Small target FULL graphs only. The existing runner owns the TP reduction."""

from contextlib import contextmanager
from functools import wraps
from hashlib import sha256
from threading import get_ident
from types import MethodType

import torch
from b4_contract import ROOT, geometry


def units(tp):
    geometry(tp)
    common = ("pack", "route", "tail")
    return common + ("wsmall", "w2", "jump_route", "jump_wsmall", "jump_w2") if tp == 2 else common


def load(tp):
    src = ROOT / "b4_moe"
    base = (ROOT.parents[1] / "build/q4a2/b4_moe/current").resolve()
    files = [src / "build.sh", *sorted(src.glob("*/*.asc")), *sorted(src.glob("*/*.cpp"))]
    want = "".join(f"{sha256(p.read_bytes()).hexdigest()}  {p.relative_to(src)}\n" for p in files)
    if not (base / "sources.sha").is_file() or (base / "sources.sha").read_text() != want:
        raise RuntimeError("Run bash tools/qwen4_a2/build.sh b4-v3 to build the current TP kernels")
    for unit in units(tp):
        folder = base / unit
        if not (folder / (unit.removeprefix("jump_") + ".so")).is_file():
            raise RuntimeError(f"Missing B4 kernel {unit}")
        torch.ops.load_library(str(folder / "bridge.so"))


def gmm(x, w, count):
    import torch_npu as op

    return op.npu_grouped_matmul(
        x=[x], weight=[w], bias=None, split_item=2, group_list_type=1, group_type=0, group_list=count
    )[0]


def experts(h, ids, wu, wd, tp):
    import torch_npu as op

    jump = tp == 2 and h.shape[0] == 4
    route = torch.ops.q4_joint_jump if jump else torch.ops.q4_joint_four
    # Only the TP2 Cube pair consumes the packed counters. CANN GMM
    # requires the ordinary 256 per-expert int64 counts.
    z, inv, count = route.run(h, ids, tp == 2)
    if tp == 2:
        up = (torch.ops.q4_up_jump if jump else torch.ops.q4_up_four).run(z, wu, count, 9)
        y = (torch.ops.q4_down_jump if jump else torch.ops.q4_down_four).run(op.npu_swiglu(up, dim=-1), wd, count, 7)
    else:
        y = gmm(op.npu_swiglu(gmm(z, wu, count), dim=-1), wd, count)
    return y, inv


class Shard:
    def __init__(self, tp, router, gu, gate, down, wu, wd):
        import torch_npu as op

        self.tp = tp
        self.device = router.device
        w = 512 // tp
        self.width = w
        for t, shape, fmt in (
            (router, (256, 2048), 2),
            (gu, (2 * w, 2048), 2),
            (gate, (1, 2048), 2),
            (down, (2048, w), 2),
            (wu, (256, 2048, 2 * w), 29),
            (wd, (256, w, 2048), 29 if tp == 2 else 2),
        ):
            if (
                t.device.type != "npu"
                or t.device != self.device
                or t.dtype != torch.bfloat16
                or t.shape != shape
                or t.data_ptr() % 32
                or t.storage_offset()
                or op.get_npu_format(t) != fmt
                or (t.stride() != (shape[1] * shape[2], 1, shape[1]) if fmt == 29 else not t.is_contiguous())
            ):
                raise ValueError(
                    f"unsupported TP{tp} layout expected={shape} actual={t.shape} "
                    f"stride={t.stride()} fmt={op.get_npu_format(t)}"
                )
        self.down, self.wu, self.wd = down, wu, wd
        self.proj = torch.cat((router, gu, gate, gate.new_zeros((15, 2048))), dim=0)

    def __call__(self, h):
        import torch_npu as op

        m = h.shape[0]
        v = torch.mm(h, self.proj.t(), out_dtype=torch.float32)
        logits = v.new_empty((m, 256))
        up = h.new_empty((m, 2 * self.width))
        gate = h.new_empty((m, 1))
        torch.ops.q4_gate_unpack.split(v, logits, up, gate, True)
        prob, ids, _ = op.npu_moe_gating_top_k(
            logits,
            k=8,
            k_group=1,
            group_count=1,
            group_select_mode=1,
            renorm=1,
            norm_type=0,
            out_flag=False,
            routed_scaling_factor=1.0,
            eps=1e-20,
            bias=None,
        )
        y, inv = experts(h, ids, self.wu, self.wd, self.tp)
        shared = torch.nn.functional.linear(op.npu_swiglu(up, dim=-1), self.down)
        return torch.ops.q4_merge_tail.run(
            y, inv, prob, shared, torch.sigmoid(gate), 2, 4 if m == 4 else 2 if m == 8 else 1
        )


def bind(r, tp):
    from vllm_ascend.models.qwen4_exp.model import upstream_model as up
    from vllm_ascend.ops.fused_moe import fused_moe as moe
    from vllm_ascend.ops.fused_moe import routed_experts
    from vllm_ascend.ops.fused_moe.router import fused_topk_router

    if r.dp_size != 1 or r.use_pp or r.lora_config or r.pcp_manager is not None:
        raise ValueError("expected plain TP")
    layers = sorted((d.layer_idx, d.mlp) for d in r.model.modules() if isinstance(d, up.Qwen4ExpDecoderLayer))
    if [i for i, _ in layers] != list(range(40)):
        raise ValueError("expected 40 target layers")
    items = []
    for j, mlp in layers:
        if not (
            isinstance(mlp, up.Qwen4ExpSparseMoeBlock)
            and not mlp.replicate_shared_expert
            and not mlp.is_fused_shared_expert_enabled
            and mlp.tp_size == tp
            and not mlp.enable_eplb
            and not mlp.is_sequence_parallel
            and mlp.n_routed_experts == 256
            and not mlp.n_redundant_experts
        ):
            raise ValueError("unsupported expert partition")
        (obj,) = [x for x in mlp.modules() if isinstance(x, moe.AscendMoERunner)]
        sh = obj.ascend_shared_experts
        ex = obj.routed_experts
        router = ex.router
        if not (
            "_forward_impl" not in vars(obj)
            and obj._forward_impl.__func__ is moe.AscendMoERunner._forward_impl
            and obj.is_internal_router
            and not hasattr(obj.gate, "weight_fp32")
            and obj.moe_config.tp_size == tp
            and not obj.moe_config.is_sequence_parallel
            and obj.moe_config.hidden_dim == 2048
            and obj.moe_config.hidden_dim_unpadded in (0, 2048)
            and not obj._megamoe_shared_expert_fused
            and not obj._shared_gate_add_enabled
            and obj.routed_output_transform is obj.routed_input_transform is None
            and obj.routed_scaling_factor == 1
            and not obj._should_reduce_routed_before_combine()
            and sh.parallel_mode().name == "TENSOR_PARALLEL"
            and not sh.multistream_overlap
            and sh.layer is mlp.shared_expert
            and obj.gate is mlp.gate
            and sh.layer.expert_gate is mlp.shared_expert_gate
            and obj.gate.is_unquantized
            and obj.gate.out_dtype == torch.float32
        ):
            raise ValueError("unsupported reduction or shared expert mode")
        mods = [obj.gate, sh.layer.gate_up_proj, sh.layer.expert_gate, sh.layer.down_proj]
        if not (
            all(getattr(x, "bias", None) is None for x in mods)
            and isinstance(ex, routed_experts.AscendRoutedExperts)
            and not ex.apply_router_weight_on_input
            and type(router) is fused_topk_router.AscendFusedTopKRouter
            and router.top_k == 8
            and router.num_logical_experts == 256
            and router.renormalize
            and router.scoring_func == "softmax"
            and router.routed_scaling_factor == 1
            and router.e_score_correction_bias is router.tid2eid is router.bias_vl is None
            and not router.use_grouped_topk
            and router.custom_routing_function is None
            and not getattr(ex, "mix_placement", False)
        ):
            raise ValueError("unsupported routing")
        items.append((obj, j, Shard(tp, *(x.weight for x in mods), ex.w13_weight, ex.w2_weight)))
    if len({id(o) for o, _, _ in items}) != 40:
        raise ValueError("shared runner")
    return items


class Capture:
    def __init__(self, runner, rank, verify):
        from vllm.distributed import get_tp_group

        self.runner, self.rank = runner, rank
        self.tp = get_tp_group().world_size
        self.hits = {}
        self.errors = None
        load(self.tp)
        try:
            with torch.inference_mode():
                self.items = bind(runner, self.tp)
        except (ValueError, AttributeError) as exc:
            self.items = []
            print(f"B4_MOE_FALLBACK rank={rank} {exc}", flush=True)
        if verify and self.items:
            self.errors = torch.zeros(40, dtype=torch.int32, device=self.items[0][2].device)

    def check(self):
        # Read only from sample(), outside graph capture and only in verification runs.
        bad = self.errors.cpu().nonzero().flatten().tolist()
        if bad:
            raise RuntimeError(f"B4 MoE mismatch rank={self.rank} layers={bad}. Retry with --no-b4-moe")

    def hook(self, owner, j, shard, tid):
        import torch_npu as op

        from vllm_ascend.ops.fused_moe import fused_moe as moe

        old = owner._forward_impl

        @wraps(old)
        def call(obj, hidden_states, router_logits, shared_experts_input, input_ids=None):
            h = hidden_states
            args = (h, router_logits, shared_experts_input, input_ids)

            def same(x):
                return x is h or (
                    x is not None
                    and x.shape == h.shape
                    and x.device == h.device
                    and x.dtype == h.dtype
                    and x.stride() == h.stride()
                    and x.data_ptr() == h.data_ptr()
                )

            m = h.shape[0]
            if not (
                tid == get_ident()
                and m in range(4, 33, 4)
                and h.shape == (m, 2048)
                and h.dtype == torch.bfloat16
                and h.device == shard.device
                and h.is_contiguous()
                and not h.data_ptr() % 32
                and op.get_npu_format(h) in (0, 2)
                and not torch.is_grad_enabled()
                and torch.npu.is_current_stream_capturing()
                and moe._EXTRA_CTX.moe_comm_type == moe.MoECommType.ALLGATHER
                and not obj._fused_output_is_reduced
                and not obj._should_reduce_routed_before_combine()
                and same(router_logits)
                and (shared_experts_input is None or same(shared_experts_input))
            ):
                return old(*args)
            got = shard(h)
            self.hits.setdefault(m, set()).add(j)
            if self.errors is None:
                return got
            ref = old(*args)
            for x, y in zip(got, ref, strict=True):
                if x.dtype != y.dtype or x.shape != y.shape:
                    raise RuntimeError("B4 MoE verification shape mismatch")
                self.errors[j].add_((x.view(torch.int16) != y.view(torch.int16)).any().int())
            return ref

        return MethodType(call, owner)

    @contextmanager
    def during(self):
        from vllm_ascend.worker.v2 import aclgraph_utils as acl

        base = acl.ModelWithContext.forward
        tid = get_ident()

        @wraps(base)
        def run(w, *a, **kw):
            if (
                tid != get_ident()
                or w.original_model is not self.runner.model
                or w.is_draft_model
                or not self.items
                or not torch.npu.is_current_stream_capturing()
                or acl.get_forward_context().cudagraph_runtime_mode != acl.CUDAGraphMode.FULL
            ):
                return base(w, *a, **kw)
            installed = []
            try:
                for obj, j, shard in self.items:
                    obj._forward_impl = self.hook(obj, j, shard, tid)
                    installed.append(obj)
                return base(w, *a, **kw)
            finally:
                for obj in installed:
                    del obj._forward_impl

        acl.ModelWithContext.forward = run
        try:
            yield
        finally:
            acl.ModelWithContext.forward = base
        if self.errors is not None:
            self.errors.zero_()
        counts = {k: len(v) for k, v in sorted(self.hits.items())}
        print(
            f"B4_MOE_CAPTURE TP{self.tp} rank={self.rank} layers_by_rows={counts} verify={self.errors is not None}",
            flush=True,
        )
