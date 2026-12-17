# SPDX-License-Identifier: Apache-2.0
"""Synchronized white-box measurements for bench_model.py --cuts."""

import math
import statistics
import time

import torch
import torch_npu


def measure_cuts(x, layers, step, ids, offsets, at, past):
    from vllm_ascend._310p.ops.qwen4_state import ngram_ids

    n = len(x)
    dev = x.device
    sync = torch.npu.synchronize

    def probe(name, fn):
        fn()
        samples = []
        for _ in range(7):
            sync()
            start = time.perf_counter_ns()
            for _ in range(4):
                fn()
            sync()
            samples.append(round((time.perf_counter_ns() - start) / 4e6, 4))
        print("CUT", n, past, name, statistics.median(samples), samples, flush=True)

    def enqueue(name, fn):
        # Exclude final synchronization. Queue pressure can still affect submission.
        fn()
        samples = []
        for _ in range(9):
            sync()
            start = time.perf_counter_ns()
            fn()
            samples.append(round((time.perf_counter_ns() - start) / 1e6, 4))
        sync()
        print("SUBMIT", n, name, statistics.median(samples), samples, flush=True)

    hc = layers[2].attn_hyper_connection
    h = x.repeat(1, 4)
    down = hc.input_mix_weight_down_block_inject
    up = hc.input_mix_weight_up
    low = torch.ops.qwen4_310p.hc_silu
    gate = torch.ops.qwen4_310p.gate_mix
    if past != 3800:
        d = down(h)
        a = low(d)
        u = up(a)
        print(
            "LAYOUT",
            n,
            down.weight.shape,
            up.weight.shape,
            torch_npu.get_npu_format(down.weight),
            torch_npu.get_npu_format(up.weight),
        )

        def copies():
            for name, t in (("norm", h), ("low", d), ("gate", u)):
                tmp = torch.empty_like(t)
                probe(name + "_copy", lambda tmp=tmp, t=t: tmp.copy_(t))

        copies()
        enqueue("down", lambda: down(h))
        enqueue("up", lambda: up(a))
        enqueue("gate", lambda: gate(h, u, 2048))
        probe("launch_low1", lambda: low(d[:1]))
        probe("launch_gate1", lambda: gate(h[:1], u[:1], 2048))
        probe("down", lambda: down(h))
        probe("silu", lambda: low(d))
        probe("up", lambda: up(a))
        probe("gate", lambda: gate(h, u, 2048))
        probe("mix", lambda: hc._mix(h, h))
        probe("combine_mix", lambda: hc.combine_and_mix(h, x, d[:, 256:260]))
        if n % 16:
            p = (n + 15) // 16 * 16
            hp = torch.zeros((p, 8192), dtype=h.dtype, device=dev)
            hp[:n].copy_(h)
            ap = low(down(hp))
            probe("pad_down", lambda: down(hp))
            probe("pad_up", lambda: up(ap))
            probe("pad_mix_no_copy", lambda: hc._mix(hp, hp))

            def copy_mix():
                hp[:n].copy_(h)
                return hc._mix(hp, hp)

            probe("pad_copy_mix", copy_mix)

            def split():
                cut = n // 16 * 16
                return hc._mix(h[:cut], h[:cut]), hc._mix(h[cut:], h[cut:])

            probe("split_mix_nocat", split)
        ple = layers[1].ple
        emb = ple.ple_embedding

        def hash_ids():
            return ngram_ids(
                step, emb.eos_token_id, emb.layer_multipliers, emb.ngram_heads_vocab_sizes, emb.ngram_heads_offsets
            )

        idx = hash_ids()
        cpu = emb.ngram_embedding(idx, dev).cpu()
        probe("hash_cpu", hash_ids)
        probe("ple_h2d", lambda: cpu.to(dev))
        probe("ple_table_h2d", lambda: emb.ngram_embedding(idx, dev))
        probe("ple_all", lambda: ple(h, ids, offsets, step.history))
        embedded = cpu.view(n, -1).to(dev)
        probe("ple_proj", lambda: (ple.key_proj(embedded), ple.value_proj(embedded)))
        pk, _ = ple.key_proj(embedded)
        pv, _ = ple.value_proj(embedded)

        def ple_gate():
            k, q = ple.norm_key(pk), ple.norm_query(h)
            dot = (k.float() * q.float()).view(-1, 4, 2048).sum(-1, keepdim=True) / math.sqrt(2048)
            g = torch.sigmoid(dot.sign() * dot.abs().clamp_min(1e-6).sqrt())
            return ple.norm_conv((g * pv.float().unsqueeze(1)).flatten(1).half())

        probe("ple_gate_norm", ple_gate)
    if n != 64:
        return
    from vllm_ascend._310p.ops.qwen4_index import pack_decode

    att = layers[3].self_attn
    ix = att.indexer
    ix.keys.normal_()
    ix.tail.normal_()
    cache = att.rotary_emb.cos_sin_cache
    qk, _ = ix.index_qk_proj(x)
    _, sel = ix.select(qk, step.rows, cache)
    slots = torch.arange(n, device=dev)
    keys = ix.keys[:n, : (past + 1) // 4]
    q = qk[:, :512].reshape(n, 4, 128).contiguous()

    def score():
        return torch.bmm(q, keys.transpose(1, 2)).float().relu().sum(1)

    scores = score()
    probe("qk_proj", lambda: ix.index_qk_proj(x))
    probe("select", lambda: ix.select(qk, step.rows, cache))
    probe("keys_gather", lambda: ix.keys.index_select(0, slots))
    probe("score", score)
    probe("topk", lambda: scores.topk(512, dim=-1, sorted=False))
    probe("sort", lambda: scores.sort(dim=-1, descending=True))
    for label, case in (("random", scores), ("tie", torch.zeros_like(scores))):
        a = case.topk(512, dim=-1, sorted=False).indices.cpu().sort(1).values
        b = case.sort(dim=-1, descending=True).indices[:, :512].cpu().sort(1).values
        print("TIE", label, int((a != b).sum()), flush=True)
    k, v = att.attn.kv_cache
    table = at.block_tables

    def pack():
        return pack_decode(sel, table, k, v)

    def memory(name, fn):
        sync()
        torch.npu.reset_peak_memory_stats()
        before = torch.npu.memory_allocated()
        result = fn()
        sync()
        print("ALLOC", past, name, torch.npu.max_memory_allocated() - before, flush=True)
        return result

    packed = memory("pack", pack)
    query = x.view(n, 8, 256)
    out = torch.empty_like(query)

    def pa(args):
        ck, cv, bt, counts = args
        torch_npu._npu_paged_attention(
            query=query,
            key_cache=ck,
            value_cache=cv,
            block_table=bt,
            context_lens=counts,
            num_heads=8,
            num_kv_heads=1,
            scale_value=1 / 16,
            out=out,
        )

    indices, lengths = sel

    def meta():
        tail = torch.where(lengths % 4 == 0, 0, lengths // 4)
        groups = torch.cat((indices.int(), tail[:, None].expand(-1, 16)), 1)
        return (table.gather(1, (groups // 16).long()) * 16 + groups % 16).view(-1, 16)

    physical = meta()
    probe("address", meta)
    probe("dma", lambda: torch.ops.qwen4_310p.pack_pages(k, v, physical, packed[0], packed[1]))

    def compact_args():
        extra = 8 - table.size(1) % 8
        return indices.int().contiguous().view(-1, 16), torch.cat((table, lengths[:, None].expand(-1, extra)), 1)

    logical, mapping = compact_args()
    probe("compact_args", compact_args)
    probe("mapped_dma", lambda: torch.ops.qwen4_310p.pack_pages(k, v, logical, packed[0], packed[1], mapping))
    probe("pack", pack)
    probe("pa", lambda: pa(packed))
    probe("pack_pa", lambda: pa(pack()))
    memory("pack_pa", lambda: pa(pack()))


def paired_forward(n, past, run_q3, run_q4, run_model, reset, parent=True):
    """Alternate order and keep reference dispatch patches outside the timing interval."""
    from contextlib import ExitStack, contextmanager
    from unittest.mock import patch

    if parent == "fda178e":
        import qwen4_hc_fda178e as old_hc
        import qwen4_index_fda178e as old_index
    else:
        import qwen4_hc_723544c as old_hc
        import qwen4_index_723544c as old_index

    from vllm_ascend._310p.ops import qwen4_hc, qwen4_qsa

    @contextmanager
    def dispatch(label):
        with ExitStack() as stack:
            if label == "no_fusion":
                stack.enter_context(patch.object(qwen4_hc, "_can_fuse_up", lambda n, layer: False))
            elif label == "trial_64":
                # Benchmark only. Reuse the long path's layout checks.
                eligible = qwen4_hc._can_fuse_up
                stack.enter_context(patch.object(qwen4_hc, "_can_fuse_up", lambda n, layer: eligible(3600, layer)))
            if label.startswith("base"):
                stack.enter_context(patch.object(qwen4_qsa, "decode_index", old_index.decode_index))
                stack.enter_context(patch.object(qwen4_qsa, "pack_decode", old_index.pack_decode))
                for name in ("combine_and_mix", "_mix"):
                    stack.enter_context(
                        patch.object(qwen4_hc.GatedResidual310, name, getattr(old_hc.GatedResidual310, name))
                    )
            yield

    def logits(label):
        with dispatch(label):
            reset()
            return run_model().cpu().float()

    before = logits("base")
    if parent == "fda178e":
        ops = torch.ops.qwen4_310p
        with (
            patch.object(ops, "project_gate", wraps=ops.project_gate) as hc,
            patch.object(ops, "index_rope", wraps=ops.index_rope) as rope,
        ):
            after = logits("new")
        print("CALLS", n, past, hc.call_count, rope.call_count, flush=True)
        assert bool(hc.call_count) == (3600 <= n <= 3712)
        assert bool(rope.call_count) == (past > 0)
    else:
        after = logits("new")
    torch.testing.assert_close(before, after, rtol=0.01, atol=0.002)
    print("MATCH", n, past, float((before - after).abs().max()), flush=True)
    samples = {key: [] for key in ("q36", "base", "new", "base_plain", "new_plain")}
    if parent == "fda178e":
        samples["trial_64" if n == 64 else "no_fusion"] = []
    for i in range(11):
        order = list(samples)
        if i % 2:
            order.reverse()
        for label in order:
            with dispatch(label):
                reset()
                torch.npu.synchronize()
                t = time.perf_counter_ns()
                y = run_q3() if label == "q36" else run_q4(not label.endswith("_plain"))
                torch.npu.synchronize()
                elapsed = round((time.perf_counter_ns() - t) / 1e6, 3)
                if i:
                    samples[label].append(elapsed)
                del y
    for label, values in samples.items():
        print("PAIR", n, past, label, statistics.median(values), values, flush=True)
