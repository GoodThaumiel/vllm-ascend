#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -eo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cann=$(realpath "${1:-/usr/local/Ascend/cann-9.2.1}")
jobs=${2:-1}
python=$(command -v python3)
bundle="$root/vllm_ascend/_310p/_operator_libs"
build=$(mktemp -d)
trap 'rm -rf -- "$build"' EXIT

# CANN's optional driver probes can return nonzero from a grep pipeline.
set +o pipefail
source "$cann/set_env.sh"
set -o pipefail
mkdir -p "$build/bundle/lib"

build_project() {
    local project=$1
    shift
    cmake -S "$root/experimental/$project" -B "$build/$project" \
        -DCMAKE_BUILD_TYPE=Release -DSOC_VERSION=Ascend310P3 \
        -DASCEND_CANN_PACKAGE_PATH="$cann" -DPython3_EXECUTABLE="$python" "$@"
}

stage_library() {
    local project=$1 binding=$2 kernel=$3
    local dir="$build/$project" kernel_path
    kernel_path="$dir/lib/$kernel"
    if [[ ! -f "$kernel_path" ]]; then
        kernel_path="$dir/$kernel"
    fi
    install -m 755 "$dir/$binding" "$build/bundle/$binding"
    install -m 755 "$kernel_path" "$build/bundle/lib/$kernel"
    readelf -d "$build/bundle/$binding" | grep -F '$ORIGIN/lib'
}

build_project dflash_310p_ascendc
cmake --build "$build/dflash_310p_ascendc" --parallel "$jobs" --target dflash_310p_torch
stage_library dflash_310p_ascendc libdflash_310p_torch.so libdflash_310p_kernel.so

build_project rgdr_v310_ablation
cmake --build "$build/rgdr_v310_ablation" --parallel "$jobs" --target rgdr_v310_cube_fp16_torch
stage_library rgdr_v310_ablation librgdr_v310_cube_fp16_torch.so librgdr_v310_cube_fp16_kernel.so

build_project chunk_gdr_310p_ascendc -DREPLAYSSM_WY_PAIRED=ON -DREPLAYSSM_BUILD_PREFILL_CONV=ON
cmake --build "$build/chunk_gdr_310p_ascendc" --parallel "$jobs"
stage_library chunk_gdr_310p_ascendc libreplayssm_310p_compute_wy.so libreplayssm_310p_compute_wy_kernel.so
stage_library chunk_gdr_310p_ascendc libprefill_310p_conv.so libprefill_310p_conv_kernel.so

build_project gmm_310p_ascendc
cmake --build "$build/gmm_310p_ascendc" --parallel "$jobs" --target replayssm_310p_prefill_gmm_torch
stage_library gmm_310p_ascendc libreplayssm_310p_prefill_gmm_torch.so libreplayssm_310p_prefill_gmm_kernel.so

mkdir -p "$bundle/lib"
install -m 755 "$build"/bundle/*.so "$bundle/"
install -m 755 "$build"/bundle/lib/*.so "$bundle/lib/"
