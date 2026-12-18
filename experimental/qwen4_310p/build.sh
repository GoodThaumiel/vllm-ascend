#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -e
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
cann=${1:-/usr/local/Ascend/cann-9.2.1}
jobs=${2:-1}
set +o pipefail
source "${cann}/set_env.sh"
set -o pipefail
# AscendC rewrites device objects during linking. Never reuse partially
# linked intermediates from a previous build, or touch another build tree.
out=$(mktemp -d "$PWD/.q4-build.XXXXXX")
trap 'rm -rf -- "$out"' EXIT
cmake -S . -B "$out" -DASCEND_CANN_PACKAGE_PATH="$cann"
cmake --build "$out" -j "$jobs"
kernel=libqwen4_310p_kernel.so
source_lib="$out/lib/$kernel"
if [[ ! -f "$source_lib" ]]; then
    source_lib="$out/$kernel"
fi
mkdir -p build/lib
install -m 755 "$source_lib" "build/lib/$kernel"
install -m 755 "$out/libqwen4_310p_torch.so" build/
python3 - <<'PY'
from pathlib import Path
import torch
import torch_npu  # noqa: F401
torch.ops.load_library(str(Path("build/libqwen4_310p_torch.so").resolve()))
for op in (
    "direct", "gate_mix", "hc_silu", "combine_norm", "ple_conv", "ple_batch", "pack_pages", "project_gate", "index_rope",
    "product", "ple_gate", "square", "affine", "group_norm", "combine", "sparse_mask", "index_dot",
):
    print(getattr(torch.ops.qwen4_310p, op))
PY
