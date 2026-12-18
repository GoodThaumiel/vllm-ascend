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

## Build and install from source

Use a fresh checkout inside the official `v0.30.0-310p` base container. The
editable install builds `vllm_ascend_C` and the ACLNN vendor operators,
including the GDN H/O implementations. The `mixed192-serve` script builds the
standalone DFlash, RGDR, GMM, compute WY, Conv1d and norm libraries. A separate
CMake target builds ReplaySSM verify, compact and cursor. Use the image's
installed Torch and torch_npu for all three builds.

If the patch wheel is installed in the container, run
`python3 -m pip uninstall qwen36-310p-patch` before switching to the source
checkout. The wheel's Python import hook takes precedence over the editable
installation.

```bash
set -eo pipefail

git clone --branch replayssm-310-qwen36-patch \
  https://github.com/GoodThaumiel/vllm-ascend.git vllm-ascend-qwen36-source
cd vllm-ascend-qwen36-source

cann=/usr/local/Ascend/cann-9.2.1
jobs=2
set +o pipefail
source "$cann/set_env.sh"
set -o pipefail
export ASCEND_HOME_PATH="$cann"

SOC_VERSION=ascend310p3 COMPILE_CUSTOM_KERNELS=1 MAX_JOBS="$jobs" \
  python3 -m pip install --no-build-isolation --no-deps -e .

bash scripts/build_310p_dflash_ops.sh "$cann" "$jobs" mixed192-serve

replay_project="$PWD/experimental/replayssm_sd_310p_ascendc"
replay_build=$(mktemp -d "$replay_project/build-source.XXXXXX")
cmake -S "$replay_project" -B "$replay_build" \
  -DCMAKE_BUILD_TYPE=Release -DSOC_VERSION=Ascend310P3 \
  -DASCEND_CANN_PACKAGE_PATH="$cann" -DPython3_EXECUTABLE="$(command -v python3)"
cmake --build "$replay_build" --parallel "$jobs" --target replayssm_sd_310p_torch

bundle="$PWD/vllm_ascend/_310p/_operator_libs"
replay_kernel="$replay_build/lib/libreplayssm_sd_310p_kernel.so"
if [[ ! -f "$replay_kernel" ]]; then
  replay_kernel="$replay_build/libreplayssm_sd_310p_kernel.so"
fi
install -Dm755 "$replay_build/libreplayssm_sd_310p_torch.so" \
  "$bundle/libreplayssm_sd_310p_torch.so"
install -Dm755 "$replay_kernel" "$bundle/lib/libreplayssm_sd_310p_kernel.so"

(cd / && python3 -c 'import vllm_ascend; print(vllm_ascend.__file__)')
readelf -d "$bundle/libreplayssm_sd_310p_torch.so" | grep -F '$ORIGIN/lib'
ldd "$bundle/libreplayssm_sd_310p_torch.so" | grep -F "=> $bundle/lib/libreplayssm_sd_310p_kernel.so"
```

The printed module path should be inside the new source checkout. The
`vllm serve` command and optimization defaults are the same as for the wheel.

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
