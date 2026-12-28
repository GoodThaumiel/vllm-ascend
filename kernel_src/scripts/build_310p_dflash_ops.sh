#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -eo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
requested_profile=${3:-baseline}
prefill_profile=$requested_profile
case "$requested_profile" in
    mnbt8192-gdn-prefetch|mnbt8192-direct-qkv|mixed192-serve) prefill_profile=mnbt8192-indexed-conv ;;
esac
wy_flags=(-DREPLAYSSM_WY_PAIRED=ON -DREPLAYSSM_BUILD_PREFILL_CONV=ON)
gmm_flags=()
build_qnorm=false
build_route=false
build_hidden_norm=false
build_gated_norm=false
case "$prefill_profile" in
    baseline)
        gmm2=baseline
        ;;
    mnbt8192|mnbt8192-wy-cube|mnbt8192-wy-suffix|mnbt8192-qnorm|mnbt8192-qnorm-route|mnbt8192-indexed-gmm1|mnbt8192-hidden-norm|mnbt8192-strided-conv|mnbt8192-gdn-gate|mnbt8192-indexed-conv)
        gmm2=quant16-fused-epi-scale
        wy_flags+=(
            -DREPLAYSSM_WY_GRAM_SINGLE_STAGING=ON
            -DREPLAYSSM_WY_REUSE_GRAM_PER_KEY_HEAD=ON
            -DREPLAYSSM_WY_BATCH_SOLVE_COLUMNS=ON
            -DREPLAYSSM_WY_REUSE_BETA_BROADCAST=ON
            -DREPLAYSSM_CONV_TILE_ROWS=64
        )
        case "$prefill_profile" in
            mnbt8192-wy-cube) wy_flags+=(-DREPLAYSSM_WY_BLOCKED_SOLVE=ON) ;;
            mnbt8192-wy-suffix) wy_flags+=(-DREPLAYSSM_WY_SOLVE_SUFFIX=ON) ;;
            mnbt8192-qnorm|mnbt8192-qnorm-route|mnbt8192-indexed-gmm1|mnbt8192-hidden-norm|mnbt8192-strided-conv|mnbt8192-gdn-gate|mnbt8192-indexed-conv)
                build_qnorm=true
                wy_flags+=(-DREPLAYSSM_WY_SOLVE_SUFFIX=ON -DREPLAYSSM_BUILD_PREFILL_Q_NORM=ON)
                ;;
        esac
        ;;
    *)
        printf 'Unknown 310P prefill profile: %s\n' "$prefill_profile" >&2
        exit 2
        ;;
esac
gmm_flags+=("-DGMM2_ABLATION=$gmm2")
case "$prefill_profile" in
    mnbt8192-qnorm-route|mnbt8192-indexed-gmm1|mnbt8192-hidden-norm|mnbt8192-strided-conv|mnbt8192-gdn-gate|mnbt8192-indexed-conv)
        build_route=true
        gmm_flags+=(-DREPLAYSSM_BUILD_PREFILL_ROUTE=ON)
        ;;
esac
if [[ "$prefill_profile" == mnbt8192-indexed-gmm1 || "$prefill_profile" == mnbt8192-hidden-norm ||
    "$prefill_profile" == mnbt8192-strided-conv || "$prefill_profile" == mnbt8192-gdn-gate ||
    "$prefill_profile" == mnbt8192-indexed-conv ]]; then
    gmm_flags+=(-DREPLAYSSM_GMM1_INDEXED_PROBE=ON)
fi

if [[ "$prefill_profile" == mnbt8192-hidden-norm || "$prefill_profile" == mnbt8192-strided-conv ||
    "$prefill_profile" == mnbt8192-gdn-gate || "$prefill_profile" == mnbt8192-indexed-conv ]]; then
    build_hidden_norm=true
    wy_flags+=(-DREPLAYSSM_BUILD_PREFILL_HIDDEN_NORM=ON)
fi
if [[ "$prefill_profile" == mnbt8192-strided-conv || "$prefill_profile" == mnbt8192-gdn-gate ||
    "$prefill_profile" == mnbt8192-indexed-conv ]]; then
    wy_flags+=(-DREPLAYSSM_CONV_STRIDED_INPUT=ON)
fi
if [[ "$prefill_profile" == mnbt8192-gdn-gate || "$prefill_profile" == mnbt8192-indexed-conv ]]; then
    build_gated_norm=true
    wy_flags+=(-DREPLAYSSM_BUILD_PREFILL_GATED_NORM=ON)
fi
if [[ "$prefill_profile" == mnbt8192-indexed-conv ]]; then
    wy_flags+=(-DREPLAYSSM_CONV_INDEXED_INPUT=ON)
fi
case "$requested_profile" in
    mnbt8192-gdn-prefetch|mnbt8192-direct-qkv|mixed192-serve) wy_flags+=(-DREPLAYSSM_GATED_NORM_PREFETCH=ON) ;;
esac
if [[ "$requested_profile" == mnbt8192-direct-qkv || "$requested_profile" == mixed192-serve ]]; then
    wy_flags+=(-DREPLAYSSM_CONV_SPLIT_OUTPUT=ON)
fi
if [[ "$requested_profile" == mixed192-serve ]]; then
    wy_flags+=(-DREPLAYSSM_WY_RAW_INPUT=ON -DREPLAYSSM_WY_RHS_PAD_FLOATS=8)
    gmm_flags+=(-DREPLAYSSM_BUILD_GMM1_EXACT_PREQUANT=ON)
fi

cann=$(realpath "${1:-/usr/local/Ascend/cann-9.2.1}")
jobs=${2:-1}
python=${PYTHON_EXECUTABLE:-$(command -v python3)}
bundle="$root/vllm_ascend/_310p/_operator_libs"
scope=${4:-all}
case "$scope" in
    all) ;;
    prefill)
        for part in libdflash_310p librgdr_v310_cube_fp16; do
            if [[ ! -f "$bundle/${part}_torch.so" || ! -f "$bundle/lib/${part}_kernel.so" ]]; then
                printf 'The prefill build requires the staged baseline dependency %s\n' "$part" >&2
                exit 2
            fi
        done
        ;;
    *)
        printf 'Unknown 310P build scope: %s (expected all or prefill)\n' "$scope" >&2
        exit 2
        ;;
esac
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

if [[ "$scope" == all ]]; then
    build_project dflash_310p_ascendc
    cmake --build "$build/dflash_310p_ascendc" --parallel "$jobs" --target dflash_310p_torch
    stage_library dflash_310p_ascendc libdflash_310p_torch.so libdflash_310p_kernel.so

    build_project rgdr_v310_ablation
    cmake --build "$build/rgdr_v310_ablation" --parallel "$jobs" --target rgdr_v310_cube_fp16_torch
    stage_library rgdr_v310_ablation librgdr_v310_cube_fp16_torch.so librgdr_v310_cube_fp16_kernel.so
fi

build_project chunk_gdr_310p_ascendc "${wy_flags[@]}"
cmake --build "$build/chunk_gdr_310p_ascendc" --parallel "$jobs"
stage_library chunk_gdr_310p_ascendc libreplayssm_310p_compute_wy.so libreplayssm_310p_compute_wy_kernel.so
stage_library chunk_gdr_310p_ascendc libprefill_310p_conv.so libprefill_310p_conv_kernel.so
if "$build_qnorm"; then
    stage_library chunk_gdr_310p_ascendc libprefill_310p_q_norm.so libprefill_310p_q_norm_kernel.so
fi

if "$build_hidden_norm"; then
    stage_library chunk_gdr_310p_ascendc libprefill_310p_hidden_norm.so libprefill_310p_hidden_norm_kernel.so
fi
if "$build_gated_norm"; then
    stage_library chunk_gdr_310p_ascendc libprefill_310p_gated_norm.so libprefill_310p_gated_norm_kernel.so
fi

build_project gmm_310p_ascendc "${gmm_flags[@]}"
cmake --build "$build/gmm_310p_ascendc" --parallel "$jobs" --target replayssm_310p_prefill_gmm_torch
stage_library gmm_310p_ascendc libreplayssm_310p_prefill_gmm_torch.so libreplayssm_310p_prefill_gmm_kernel.so
if "$build_route"; then
    cmake --build "$build/gmm_310p_ascendc" --parallel "$jobs" --target prefill_310p_route_torch
    stage_library gmm_310p_ascendc libprefill_310p_route_torch.so libprefill_310p_route_kernel.so
fi
if [[ "$requested_profile" == mixed192-serve ]]; then
    cmake --build "$build/gmm_310p_ascendc" --parallel "$jobs" --target replayssm_310p_gmm1_exact_torch
    stage_library gmm_310p_ascendc libreplayssm_310p_gmm1_exact_torch.so libreplayssm_310p_gmm1_exact_kernel.so
fi

if [[ "$requested_profile" == mixed192-serve && "$scope" == all ]]; then
    build_project replayssm_sd_310p_ascendc
    cmake --build "$build/replayssm_sd_310p_ascendc" --parallel "$jobs" --target replayssm_sd_310p_torch
    stage_library replayssm_sd_310p_ascendc libreplayssm_sd_310p_torch.so libreplayssm_sd_310p_kernel.so
fi

mkdir -p "$bundle/lib"
install -m 755 "$build"/bundle/*.so "$bundle/"
install -m 755 "$build"/bundle/lib/*.so "$bundle/lib/"

# These files are owned by the build profiles. A reused base image can carry
# a prefill library that the selected profile does not build.
for optional in \
    libprefill_310p_q_norm.so lib/libprefill_310p_q_norm_kernel.so \
    libprefill_310p_route_torch.so lib/libprefill_310p_route_kernel.so \
    libprefill_310p_hidden_norm.so lib/libprefill_310p_hidden_norm_kernel.so \
    libprefill_310p_gated_norm.so lib/libprefill_310p_gated_norm_kernel.so; do
    if [[ ! -f "$build/bundle/$optional" ]]; then
        rm -f -- "$bundle/$optional"
    fi
done
