# Qwen3.6-35B-A3B on Ascend310P3

Install the wheel in the official `quay.io/ascend/vllm-ascend:v0.30.0-310p`
base image with Python 3.12, CANN 9.2.1 and torch_npu 2.10.0.post7.
The wheel contains the patched Ascend plugin, the native 310P GDN operators,
and the AscendC binding/kernel pairs. The base image continues to provide
vLLM, Torch, and the CANN runtime.

```bash
python3 -m pip install /path/to/qwen36_310p_patch-0.1.0-cp312-cp312-linux_aarch64.whl
python3 -c 'import vllm_ascend; print(vllm_ascend.__file__)'
```

The import path contains `qwen36_310p_patch_runtime`. Restart vLLM after
installing the wheel or uninstalling it with
`python3 -m pip uninstall qwen36-310p-patch`.

## Serve

Set `TARGET` and `DRAFT` to the W8A8 target and matching DFlash or DFlash2
checkpoint. Both draft architectures use `method=dflash`.
`K` is `num_speculative_tokens` and accepts 1–7. The target verifies
`K+1` positions per complete request window. The profile selects MRv1
synchronous scheduling and exact FULL decode graph sizes.

```bash
: "${TARGET:?set the target checkpoint}" "${DRAFT:?set the draft checkpoint}"
SPEC=$(python3 -c 'import json,sys; print(json.dumps(dict(method="dflash", model=sys.argv[1], num_speculative_tokens=int(sys.argv[2]), draft_tensor_parallel_size=2, draft_sample_method="greedy")))' "$DRAFT" "${K:-5}")

vllm serve "$TARGET" --tensor-parallel-size 2 --dtype float16 --quantization ascend \
  --language-model-only --max-model-len 4200 --max-num-batched-tokens 8192 --max-num-seqs 64 \
  --enable-prefix-caching --speculative-config "$SPEC" \
  --additional-config '{"replayssm_sd":true}'
```

Omit `--additional-config` for native GDN verification with the same
optimization defaults. If comparing against an earlier service, keep its KV
budget and graph capture sizes via `--kv-cache-memory-bytes` and
`--compilation-config`. The default ReplaySSM history is 16, so the command
uses the default `--replayssm-buffer-len`. vLLM applies Mamba align when
prefix caching is enabled. ReplaySSM resolves the model's default GDN cache
dtype to FP16 on this profile.

The patch selects the prefill, mixed-batch, and decode optimizations for
the FP16 Qwen 35B-A3B geometry under TP2 / PP1 / DP1 / MRv1. This covers
SplitFuse, the QKVZ and output projections, GDN/Conv1d/WY, norms, MoE routing
and GMM, and the applicable DFlash handoff, selector and ArgMax paths.
Individual kernels keep their original dtype, layout, shape and sampling
checks. Specializations for B64/K5 and the 906-row mixed batch still require
those shapes. The configured large QKVZ NZ conversion can use more temporary
memory than the ND route. Set `prefill_qkvz_nz=false` in additional config
for a deployment that needs the previous QKVZ memory behavior.

| K | Logical verify positions | ReplaySSM kernel width |
|---|---:|---:|
| 1, 2, 3 | 2, 3, 4 | 4 |
| 4, 5 | 5, 6 | 6 |
| 6, 7 | 7, 8 | 8 |

## Assemble a wheel from validated libraries

Run inside the Linux AArch64 base image. Pass an operator bundle arranged as
the `mixed192-serve` profile plus `libreplayssm_sd_310p_torch.so` and
`lib/libreplayssm_sd_310p_kernel.so`. Supply the corresponding complete
`vllm_ascend_C` and `_cann_ops_custom` directory built for 310P and this
Torch/CANN ABI. The base image's original vendor bundle may lack the GDN
chunk operators.

```bash
python3 scripts/build_qwen36_310p_patch_wheel.py \
  --operator-bundle "$OPERATOR_BUNDLE" --native-package "$NATIVE_PACKAGE" \
  --source-commit "$(git rev-parse HEAD)" --output dist
```
