# SPDX-License-Identifier: Apache-2.0
"""Exercise actual Qwen4 TP2 head geometry and arbitrary non-causal holes on 310P."""

import sys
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
    print("QSA decode B64 and prefill index PASS")


def probe(page=64):
    torch.manual_seed(19)
    torch.npu.set_device(0)
    torch.npu.set_compile_mode(jit_compile=False)
    validate_index()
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
