#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
cd "$(dirname "$0")"
cann=${ASCEND_HOME_PATH:?Source the CANN 9.3 environment first}
src=$PWD
root=$(realpath -m "$PWD/../../../build/q4a2/b4_moe")
mkdir -p "$root"
stage=$(mktemp -d "$root/lib.XXXXXXXX")
torch_dir=$(python3 -c 'from pathlib import Path; import torch; print(Path(torch.__file__).parent)')
npu_dir=$(python3 -c 'from pathlib import Path; from importlib.util import find_spec; print(Path(find_spec("torch_npu").origin).parent)')
py_include=$(python3 -c 'import sysconfig; print(sysconfig.get_path("include"))')
abi=$(python3 -c 'import torch; print(int(torch.compiled_with_cxx11_abi()))')
export LC_ALL=C
sha256sum build.sh */*.asc */*.cpp > "$stage/sources.sha"
for unit in route tail pack wsmall w2 jump_route jump_wsmall jump_w2; do
    name=${unit#jump_}
    echo "Building B4 $unit"
    mkdir "$stage/$unit"
    bisheng -x asc --npu-arch=dav-2201 -fPIC -shared -O3 -std=c++17 \
        -I"$cann/include" -I"$cann/include/ascendc" -L"$cann/lib64" -lascendcl -lruntime \
        "$src/$unit/$name.asc" -o "$stage/$unit/$name.so"
    g++ -std=c++17 -O2 -shared -fPIC -D_GLIBCXX_USE_CXX11_ABI="$abi" "$src/$unit/bridge.cpp" \
        -I"$torch_dir/include" -I"$torch_dir/include/torch/csrc/api/include" \
        -I"$npu_dir/include" -I"$npu_dir/include/third_party/acl/inc" -I"$cann/include" \
        -I"$py_include" -L"$torch_dir/lib" -L"$npu_dir/lib" \
        -ltorch_npu -ltorch_cpu -ltorch -lc10 -ldl -o "$stage/$unit/bridge.so"
done
sha256sum -c "$stage/sources.sha"
sha256sum "$stage"/*/*.so
ln -sfnT "$stage" "$root/current"
