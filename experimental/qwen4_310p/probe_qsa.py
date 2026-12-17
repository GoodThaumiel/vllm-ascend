# SPDX-License-Identifier: Apache-2.0
"""Exercise actual Qwen4 TP2 head geometry and arbitrary non-causal holes on 310P."""

import statistics
import sys
import time
from pathlib import Path

import torch
import torch_npu

ACL_FORMAT_FRACTAL_NZ = 29


def nd_to_nz_spec(mask):
    m, n = mask.shape
    data = mask.new_zeros(((m + 15) // 16 * 16, n))
    data[:m] = mask
    return data.reshape(1, -1, n // 16, 16).transpose(1, 2)


def validate_index():
    # Use strictly ordered scores so an exact set comparison is meaningful.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "vllm_ascend/_310p/ops"))
    from qwen4_index import additive_mask, decode_index, select_blocks
    from qwen4_state import Row

    width = 4224
    keys = torch.arange(1056, dtype=torch.half).view(1, -1, 1).expand(64, -1, 128).contiguous().npu()
    qk = torch.full((64, 640), 1 / 128, dtype=torch.half)
    # Reordering and short contexts, including the first sparse quartet.
    lengths = [13, 2049, 2051, 2052] + list(range(3761, 3821))
    rows = [Row(i, i + 1, leng - 1, 63 - i) for i, leng in enumerate(lengths)]
    tail = torch.empty(64, 3, 128, dtype=torch.half)
    for i, length in enumerate(lengths):
        tail[63 - i].fill_((length - 1) // 4)
        qk[i, 512:] = (length - 1) // 4
    cache = torch.cat((torch.ones(width, 32), torch.zeros(width, 32)), 1).half().npu()
    selected = decode_index(qk.npu(), rows, keys, tail.npu(), cache, torch.nn.Identity(), torch.nn.Identity())
    mask = additive_mask(*selected, width, "npu").cpu()
    for i, length in enumerate(lengths):
        truth = torch.full((width,), -10000, dtype=torch.half)
        truth[max(0, length // 4 - 512) * 4 : length] = 0
        assert torch.equal(mask[i], truth), i
    for n in [1, 7, 129, 1024]:
        q = torch.full((n, 4, 128), 1 / 128, dtype=torch.half, device="npu")
        indices = select_blocks(q, keys[0], 2051)
        expected = torch.arange(512) + torch.arange(4, 4 + n)[:, None] // 4
        assert torch.equal(indices.cpu().sort(1).values, expected)
    # Decode in slot order from a nonzero contiguous offset. A request at
    # 2051 must not take the sparse path until one more key completes.
    base = torch.arange(1056, dtype=torch.half).view(1, -1, 1).expand(11, -1, 128).contiguous().npu()
    tails = torch.zeros(11, 3, 128, dtype=torch.half, device="npu")
    data = qk[:8].clone()
    data[:, 512:] = 1024
    data = data.npu()
    for pos in range(2048, 2055):
        batch = tuple(Row(i, i + 1, pos, i + 2) for i in range(8))
        result = decode_index(data, batch, base, tails, cache, torch.nn.Identity(), torch.nn.Identity())
        if pos < 2051:
            assert result is None
        else:
            valid = additive_mask(*result, width, "npu").cpu()
            assert (valid[:, 4 : pos + 1] == 0).all() and (valid[:, :4] == -10000).all()
            assert (valid[:, pos + 1 :] == -10000).all()
    assert (base.cpu()[2:10, 512] == 1024).all()
    assert (base.cpu()[[0, 1, 10], 512] == 512).all()
    print("QSA decode B64 and prefill index PASS")


def validate_pack():
    torch.ops.load_library(str(Path(__file__).resolve().parent / "build/libqwen4_310p_torch.so"))
    for batch in (8, 32, 64):
        validate_pack_batch(batch)


def validate_pack_batch(batch):
    from qwen4_index import decode_mask, pack_decode

    lengths = [2052, 2053, 2054, 2055, 2112, 2113, 4199, 4200] if batch == 8 else [3800 - i % 31 for i in range(batch)]
    nblocks = batch * 66
    blocks = torch.randperm(nblocks).reshape(batch, 66).int()
    # The runner may expose extra unused page columns.
    table = torch.nn.functional.pad(blocks, (0, 4), value=-1).npu()
    idx = torch.stack([torch.randperm(n // 4)[:512] for n in lengths])
    device_lengths = torch.tensor(lengths, dtype=torch.int32, device="npu")
    selection = (idx.npu(), device_lengths)

    def nz(t):
        return torch_npu.npu_format_cast(t.contiguous(), ACL_FORMAT_FRACTAL_NZ)

    def make():
        return nz(torch.randn(nblocks, 16, 64, 16, dtype=torch.float16, device="npu"))

    k, v = make(), make()
    q = torch.randn(batch, 8, 256, dtype=torch.float16, device="npu")
    original = torch.empty_like(q)
    output = torch.empty_like(q)
    ones = torch.ones(batch, dtype=torch.int32)

    def baseline():
        mask = nz(nd_to_nz_spec(decode_mask(selection, 70 * 64)))
        torch_npu._npu_paged_attention_splitfuse(
            query=q,
            key_cache=k,
            value_cache=v,
            block_table=table,
            seq_len=ones,
            context_lens=device_lengths,
            num_heads=8,
            num_kv_heads=1,
            scale_value=1 / 16,
            mask=mask,
            out=original,
        )

    def pack():
        return pack_decode(selection, table, k, v)

    def fast():
        ck, cv, bt, counts = pack()
        torch_npu._npu_paged_attention(
            query=q,
            key_cache=ck,
            value_cache=cv,
            block_table=bt,
            context_lens=counts,
            num_heads=8,
            num_kv_heads=1,
            scale_value=1 / 16,
            out=output,
        )

    def bench(fn):
        fn()
        torch.npu.synchronize()
        samples = []
        for _ in range(7):
            start = time.perf_counter()
            for _ in range(3):
                fn()
            torch.npu.synchronize()
            samples.append((time.perf_counter() - start) * 1000 / 3)
        return statistics.median(samples)

    def legacy():
        return pack_decode(selection, table, k, v, fused=False)

    def peak(fn):
        torch.npu.synchronize()
        torch.npu.reset_peak_memory_stats()
        start = torch.npu.memory_allocated()
        result = fn()
        torch.npu.synchronize()
        return result, torch.npu.max_memory_allocated() - start

    def compare_packed():
        ref, before = peak(legacy)
        actual, after = peak(pack)
        for a, b in zip(ref, actual, strict=True):
            assert torch.equal(a.cpu(), b.cpu())
        print("EXACT", batch, before, after, flush=True)

    compare_packed()
    print("OLD_PACK", batch, bench(legacy), flush=True)
    old = bench(baseline)
    move = bench(pack)
    new = bench(fast)
    a, b = original.cpu().float(), output.cpu().float()
    print("PACK", batch, old, move, new, float((a - b).abs().max()), float((a - b).norm() / a.norm()), flush=True)
    torch.testing.assert_close(a, b, atol=0.002, rtol=0.01)
    if batch == 8:
        ck, cv, _, counts = pack()
        for raw, packed in ((k, ck), (v, cv)):
            src = raw.cpu().transpose(1, 2).reshape(nblocks, 64, 256)
            dst = packed.cpu().transpose(1, 2).reshape(batch, -1, 256)
            for i, n in enumerate(lengths):
                cols = torch.cat(((idx[i, :, None] * 4 + torch.arange(4)).flatten(), torch.arange(n // 4 * 4, n)))
                ref = src[blocks[i, cols // 64], cols % 64]
                assert counts.cpu()[i] == len(cols)
                assert torch.equal(ref, dst[i, : len(cols)])


def probe(page=64):
    torch.manual_seed(19)
    torch.npu.set_device(0)
    torch.npu.set_compile_mode(jit_compile=False)
    validate_index()
    validate_pack()
    for lengths, widths in [([2052, 2211], [1, 7]), ([4011, 13], [129, 13]), ([4200], [1])]:
        pages = (max(lengths) + page - 1) // page
        count = pages * len(lengths)
        table = torch.randperm(count).reshape(-1, pages).int()
        q = torch.randn(sum(widths), 8, 256).half()
        k, v = (torch.randn(count, page, 256).half() for _ in range(2))

        def pack(cache, count=count):
            x = cache.view(count, page, 16, 16).transpose(1, 2).contiguous().npu()
            return torch_npu.npu_format_cast(x, ACL_FORMAT_FRACTAL_NZ)

        columns = torch.arange(page * pages)
        expected, masks = [], []
        for i, (length, width) in enumerate(zip(lengths, widths)):
            pos = torch.arange(length - width, length)
            valid = columns[None, :] <= pos[:, None]
            valid &= (columns[None, :] // 4 + pos[:, None]) % 7 != 0
            valid |= columns[None, :] == pos[:, None]
            mask = (~valid).float() * -10000
            masks.append(mask)
            qr = q[sum(widths[:i]) : sum(widths[: i + 1])].reshape(-1, 256).float()
            logits = qr @ k[table[i]].reshape(-1, 256).float().T / 16
            probs = (logits.view(width, 8, -1) + mask[:, None]).softmax(-1)
            expected.append((probs @ v[table[i]].reshape(-1, 256).float()).half())
        mask = torch_npu.npu_format_cast(
            nd_to_nz_spec(torch.cat(masks).half()).contiguous().npu(), ACL_FORMAT_FRACTAL_NZ
        )
        output = torch.empty_like(q, device="npu")
        args = dict(
            query=q.npu(),
            key_cache=pack(k),
            value_cache=pack(v),
            mask=mask,
            block_table=table.npu(),
            seq_len=torch.tensor(widths, dtype=torch.int32),
            context_lens=torch.tensor(lengths, dtype=torch.int32, device="npu"),
            num_kv_heads=1,
            num_heads=8,
            scale_value=1 / 16,
            out=output,
        )
        torch_npu._npu_paged_attention_splitfuse(**args)
        torch.npu.synchronize()
        ref = torch.cat(expected)
        actual = output.cpu()
        print(
            lengths,
            widths,
            (actual - ref).abs().max().item(),
            (actual.float() - ref.float()).norm().item() / ref.float().norm().item(),
        )
        torch.testing.assert_close(actual, ref, atol=0.002, rtol=0.01)


if __name__ == "__main__":
    probe()
