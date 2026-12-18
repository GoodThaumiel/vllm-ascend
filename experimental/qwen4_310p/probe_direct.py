# SPDX-License-Identifier: Apache-2.0
"""Compare HC activation layouts and direct vs compact QSA with the same input."""

import sys
from pathlib import Path

import torch
import torch_npu
from probe_fusion import paired

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root.parents[1] / "vllm_ascend/_310p/ops"))
from qwen4_index import pack_decode  # noqa: E402


def projection_rows(n):
    return {3600: 3600, 3601: 3648, 3663: 3776, 3712: 3776}[n]


ops = torch.ops.qwen4_310p


def rand(*dims):
    return torch.randn(*dims, dtype=torch.float16, device="npu")


def nz(x):
    return torch_npu.npu_format_cast(x, 29)


def hc(n):
    p = projection_rows(n)
    x = rand(n, 8192)
    b = rand(n, 2048)
    inj = rand(n, 272)[:, 256:260]
    gamma = rand(8192) * 0.1
    d, u = nz(rand(272, 8192) * 0.01), nz(rand(8192, 256) * 0.01)

    def combine():
        return ops.combine_norm(x, b, inj, gamma, 1e-6, p)

    _, a = combine()
    linear = torch.nn.functional.linear

    def down():
        return linear(a, d)

    projection = down()
    low = ops.hc_silu(projection[:n], True)

    def up():
        return ops.project_gate(a[:n], low, u, True)

    def full():
        y, h = combine()
        pr = linear(h, d)
        return y, pr, ops.project_gate(h[:n], ops.hc_silu(pr[:n], True), u, True)

    if "--base" in sys.argv:
        z = nz(a)
        r = linear(z, d)
        print("NZ", n, torch_npu.get_npu_format(r), tuple(r.shape), torch.equal(projection.cpu(), r.cpu()))
        print(
            "HC",
            n,
            "combine down transdata nzdown silu up full",
            paired(
                combine, down, lambda: nz(a), lambda: linear(z, d), lambda: ops.hc_silu(projection[:n], True), up, full
            ),
        )
    if "--trial" in sys.argv or "--edges" in sys.argv:
        hc_trial(n, p, x, b, inj, gamma, d, u, full)


def attend(n, mode):
    lens = (
        ([1, 2051, 2052, 2053, 2054, 2055, 3799, 3800, 3801, 3802, 4199, 4200] * n)[:n]
        if mode == "mixed"
        else [mode] * n
    )
    table = torch.randperm(n * 66).reshape(n, 66).int().npu()
    ids = torch.stack(
        [torch.randperm(length // 4)[:512] if length >= 2052 else torch.arange(512) for length in lens]
    ).npu()
    lengths = torch.tensor(lens, dtype=torch.int32).npu()
    k, v = (nz(rand(n * 66, 16, 64, 16)) for _ in range(2))
    q = rand(n, 8, 256)

    def pack():
        return pack_decode((ids, lengths), table, k, v)

    ck, cv, bt, _ = pack()
    counts = torch.tensor([min(length, 2048 + length % 4) for length in lens], dtype=torch.int32).npu()

    def pa(kc, vc, blocks):
        out = torch.empty_like(q)
        torch_npu._npu_paged_attention(
            query=q,
            key_cache=kc,
            value_cache=vc,
            block_table=blocks,
            context_lens=counts,
            num_heads=8,
            num_kv_heads=1,
            scale_value=1 / 16,
            out=out,
        )
        return out

    def compact():
        return pa(*pack()[:3])

    def prepacked():
        return pa(ck, cv, bt)

    layout = torch.tensor([[length, i] for i, length in enumerate(lens)], dtype=torch.int32).npu()
    ones = torch.ones(n, dtype=torch.int32)

    def mask():
        m = torch_npu.empty_with_format(size=(1, 264, n, 16), dtype=torch.half, device="npu", acl_format=29)
        ops.sparse_mask(ids.int(), layout, m)
        return m

    def direct(m):
        out = torch.empty_like(q)
        torch_npu._npu_paged_attention_splitfuse(
            query=q,
            key_cache=k,
            value_cache=v,
            block_table=table,
            context_lens=lengths,
            seq_len=ones,
            mask=m,
            num_heads=8,
            num_kv_heads=1,
            scale_value=1 / 16,
            out=out,
        )
        return out

    ref = compact().cpu()

    def check(name, out):
        a = out.cpu()
        print(
            name, n, mode, "error", float((a - ref).abs().max()), float((a.float() - ref).norm() / ref.float().norm())
        )
        torch.testing.assert_close(a, ref, atol=0.002, rtol=0.01)

    if "--base" in sys.argv:
        m = mask()
        check("direct", direct(m))
        print(
            "QSA",
            n,
            mode,
            "pack pa compact mask direct mask+direct",
            paired(pack, prepacked, compact, mask, lambda: direct(m), lambda: direct(mask())),
        )
    if "--sparse" in sys.argv or "--edges" in sys.argv:
        sparse_trial(n, mode, q, k, v, ids, table, lengths, compact, check)


def hc_trial(n, p, x, b, inj, gamma, d, u, full):
    def new(mode):
        y, h = ops.combine_norm(x, b, inj, gamma, 1e-6, p)
        pr = torch.nn.functional.linear(h, d)
        low = ops.hc_silu(pr[:n], True, True)
        return y, pr, ops.project_gate(h[:n], low, u, True, mode)

    ref = full()
    for mode in (1, 2):
        a = new(mode)
        for old, cand in zip(ref, a, strict=True):
            for t, r in zip(old.split(64), cand.split(64), strict=True):
                assert torch.equal(t.cpu(), r.cpu()), (n, mode, old.shape)
    print("HC signed", n, "old new64 new96", paired(full, lambda: new(1), lambda: new(2)))


def sparse_trial(n, mode, q, k, v, ids, table, lengths, compact, check):
    def new():
        meta = torch.cat((table, lengths[:, None].expand(-1, 6)), 1)
        return ops.direct(q.flatten(1), k, v, ids.int(), meta).view_as(q)

    print("submitting", n, mode)
    observed = new()
    torch.npu.synchronize()

    check("sparse", observed)
    print("KERNEL", n, mode, paired(compact, new))

    def peak(call):
        torch.npu.synchronize()
        baseline = torch.npu.memory_allocated()
        torch.npu.reset_peak_memory_stats()
        out = call()
        torch.npu.synchronize()
        delta = torch.npu.max_memory_allocated() - baseline
        del out
        return delta

    print("peak extra allocated bytes", n, mode, peak(compact), peak(new))


def stress():
    # Poison all uncommitted KV rows. Incomplete quartets must never
    # contribute NaNs even for a single-token lane sharing the graph.
    n = 16
    pages = n * 66
    lens = [1, 2, 3, 4, 5, 63, 64, 65, 2047, 2048, 2049, 2050, 2051, 2052, 3799, 3800]
    query = rand(n, 8, 256)
    table = torch.randperm(pages).reshape(n, 66)

    def make(lengths):
        ids = torch.stack(
            [torch.randperm(length // 4)[:512] if length >= 2052 else torch.arange(512) for length in lengths]
        )
        meta = torch.cat((table, torch.tensor(lengths)[:, None].expand(-1, 6)), 1).int()
        cpu = [torch.randn(pages, 64, 256, dtype=torch.float16) for _ in range(2)]
        ref = []
        for i, length in enumerate(lengths):
            keep = min(512, length // 4)
            valid = torch.cat(
                ((ids[i, :keep, None] * 4 + torch.arange(4)).flatten(), torch.arange(length - length % 4, length))
            )
            for cache in cpu:
                if length % 64:
                    cache[table[i, length // 64], length % 64 :] = float("nan")
            kk, vv = [c[table[i, valid // 64], valid % 64].float() for c in cpu]
            ref.append(((query[i].cpu().float() @ kk.T) / 16).softmax(dim=-1) @ vv)
        device = [nz(c.view(pages, 64, 16, 16).transpose(1, 2).contiguous().npu()) for c in cpu]
        return (*device, ids.int().npu(), meta.npu()), torch.stack(ref)

    args, ref = make(lens)

    def op():
        return ops.direct(query.flatten(1), *args).view_as(query)

    def compare(y, expected):
        y = y.cpu().float()
        torch.testing.assert_close(y, expected, atol=0.002, rtol=0.01)
        print("CPU", float((y - expected).abs().max()), float((y - expected).norm() / expected.norm()))

    compare(op(), ref)
    s = torch.npu.Stream()
    with torch.npu.stream(s):
        graph = torch.npu.NPUGraph()
        torch.npu.synchronize()
        with torch.npu.graph(graph, stream=s):
            output = op()
        graph.replay()
        compare(output, ref)
        for shift in (0, 1, 2, 3):
            table = table.flip(0)
            changed, ref = make([x + shift for x in [3800, 4197, 128, 1024, 2048, 2052, 2056, 1] * 2])
            for dst, src in zip(args, changed, strict=True):
                dst.copy_(src)
            graph.replay()
            compare(output, ref)
        print("GRAPH PASS", paired(graph.replay))


if __name__ == "__main__":
    torch.npu.set_device(0)
    torch.npu.set_compile_mode(jit_compile=False)
    torch.manual_seed(42)
    torch.ops.load_library(str(root / "build/libqwen4_310p_torch.so"))
    with torch.inference_mode():
        if "--stress" in sys.argv:
            stress()
        if "--base" in sys.argv or "--trial" in sys.argv:
            for n in (3600, 3663):
                hc(n)
        if "--base" in sys.argv or "--sparse" in sys.argv:
            for n, mode in ((64, 3800), (64, "mixed"), (32, 3800), (16, 3800)):
                attend(n, mode)
        if "--edges" in sys.argv:
            for n in (3601, 3712):
                hc(n)
            for n, mode in ((8, 3800), (8, "mixed"), (64, 32), (64, 2052)):
                attend(n, mode)
