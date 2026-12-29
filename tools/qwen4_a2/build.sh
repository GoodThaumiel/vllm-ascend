#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
cd "$(dirname "$0")/../.."
root=$PWD
tool=$root/tools/qwen4_a2
out=$root/build/q4a2
pkg=$out/site/vllm_ascend
cann=${ASCEND_HOME_PATH:?Source the paired CANN 9.3.0.P253 environment first}
mode=${1:-all}
case "$mode" in
    plugin|textgr|textgr-mid|full|b4-v2|b4-v3|a3-full|all) ;;
    *) echo "usage: bash tools/qwen4_a2/build.sh [plugin|textgr|textgr-mid|full|b4-v2|b4-v3|a3-full|all]" >&2; exit 2 ;;
esac
unset Q4_A3_LAYOUT
export SOC_VERSION=ascend910b4 COMPILE_CUSTOM_KERNELS=1
if [[ $mode == b4-v2 || $mode == b4-v3 ]]; then
    [[ -e $pkg/_build_info.py ]] || { echo 'Build the A2 full bundle first' >&2; exit 1; }
    python3 "$tool/refresh.py"
    [[ -f "$pkg/models/qwen4_exp/_textgr/M64.so" && -f build/qsa_pack/current/bridge.so && -f build/qsa_decode/current/bridge.so ]] || {
        echo 'Run bash tools/qwen4_a2/build.sh full before building a B4 profile' >&2
        exit 1
    }
    bash "$tool/b4_step/build.sh"
    if [[ $mode == b4-v3 ]]; then
        bash "$tool/b4_moe/build.sh"
    fi
    exit 0
fi
if [[ $mode == a3-full ]]; then
    export Q4_A3_LAYOUT=1 SOC_VERSION=ascend910_9362
    out=$root/build/q4a3
    pkg=$out/site/vllm_ascend
    python3 "$tool/stage_a3.py"
elif [[ $mode == full ]]; then
    python3 "$tool/refresh.py"
fi
command -v bisheng
printf 'CANN=%s SOC=%s\n' "$(realpath "$cann")" "$SOC_VERSION"
mkdir -p "$out"
if [[ $mode == all || $mode == plugin ]]; then
    if [[ ! -d csrc/third_party/catlass/include ]]; then
        git submodule update --init csrc/third_party/catlass
    fi
    test -d csrc/third_party/catlass/include
    if [[ -e csrc/third_party/catlass/.git ]]; then
        test "$(git -C csrc/third_party/catlass rev-parse HEAD)" = "$(git rev-parse HEAD:csrc/third_party/catlass)"
    fi
    wheel=$(mktemp -d "$out/wheels.XXXXXXXX")
    python3 -m pip wheel --no-deps --no-build-isolation -v -w "$wheel" .
    python3 -m pip install --no-deps --no-index --target "$wheel/site" "$wheel"/vllm_ascend-*.whl
    (
        cd "$wheel/site"
        python3 - <<'PY'
from vllm_ascend import _build_info
from pathlib import Path
assert _build_info.__device_type__ == "A2", _build_info.__file__
pkg = Path("vllm_ascend")
assert list(pkg.glob("vllm_ascend_C*.so")), "native plugin missing"
assert (pkg / "_cann_ops_custom/vendors").is_dir(), "ACLNN bundle missing"
print("A2 plugin verified", _build_info.__file__)
PY
    )
    ln -sfnT "$wheel/site" "$out/site"
fi
[[ $mode != plugin ]] || exit 0
[[ -e $pkg/_build_info.py ]] || { echo 'Build plugin first' >&2; exit 1; }
src=$tool/textgr
ops=$cann/opp/built-in/op_impl/ai_core/tbe/impl/ops_transformer/ascendc
headers=$ops/text_gated_residual/op_kernel
(cd "$headers" && sha256sum -c "$src/headers.sha")
stage=$(mktemp -d "$out/textgr.XXXXXXXX")
variants=(Dnkv Pgv)
mid=0
if [[ $mode != textgr ]]; then
    variants+=(M64)
    mid=1
fi
for variant in "${variants[@]}"; do
    small=0
    if [[ $variant != Pgv ]]; then small=1; fi
    work=$stage/$variant
    mkdir -p "$work"
    cp -rL "$headers"/{arch22,hc_vector_fallback.hpp,catlass_hc_forward_mul_sum_tiling_data.h} "$work/"
    python3 "$src/specialize.py" "$work" "$variant"
    bisheng -x asc --npu-arch=dav-2201 -fPIC -shared -O3 -std=c++17 -Wno-c++11-narrowing \
        -I"$work" -I"$ops/common/catlass/include" -I"$cann/include" -I"$cann/include/ascendc" \
        -L"$cann/lib64" -lascendcl -lruntime -DSMALL="$small" -DMERGE="$((1-small))" \
        "$src/tgr.asc" -o "$stage/$variant.so"
done
torch_dir=$(python3 -c 'from pathlib import Path; import torch; print(Path(torch.__file__).parent)')
npu_dir=$(python3 -c 'from pathlib import Path; from importlib.util import find_spec; print(Path(find_spec("torch_npu").origin).parent)')
py_include=$(python3 -c 'import sysconfig; print(sysconfig.get_path("include"))')
abi=$(python3 -c 'import torch; print(int(torch.compiled_with_cxx11_abi()))')
g++ -std=c++17 -O2 -shared -fPIC -D_GLIBCXX_USE_CXX11_ABI="$abi" -DQ4_TEXTGR_MID="$mid" "$src/bridge.cpp" \
    -I"$torch_dir/include" -I"$torch_dir/include/torch/csrc/api/include" \
    -I"$npu_dir/include" -I"$npu_dir/include/third_party/acl/inc" -I"$cann/include" \
    -I"$py_include" -L"$torch_dir/lib" -L"$npu_dir/lib" \
    -ltorch_npu -ltorch_cpu -ltorch -lc10 -ldl -o "$stage/bridge.so"
sha256sum "$stage"/*.so
if [[ $mode == full || $mode == a3-full || $mode == all ]]; then
    bash "$tool/qsa_decode/build.sh"
    bash "$tool/qsa_pack/build.sh"
fi
ln -sfnT "$stage" "$pkg/models/qwen4_exp/_textgr"
