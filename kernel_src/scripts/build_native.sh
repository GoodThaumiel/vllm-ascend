#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run only in the disposable build tree prepared by the pip backend.
set -e
root=$(cd -- "$(dirname -- "$0")/.." && pwd)
cd "$root"
python=$1
cann=$2
jobs=$3
export PYTHON_EXECUTABLE="$python" MAX_JOBS="$jobs" SOC_VERSION=ascend310p3
export GIT_CONFIG_GLOBAL="$root/.build-gitconfig" VLLM_BATCH_INVARIANT=0
export VLLM_ASCEND_BUILD_CACHE_DIR="$root/csrc/build_cache"
# CANN checks optional driver files using grep.
set +o pipefail
source "$cann/set_env.sh"
set -o pipefail
export PATH="$(dirname "$python"):$PATH"

echo '[310P] Compiling 310P ACLNN vendor including legacy GDN H/O'
bash -e csrc/build_aclnn.sh "$root" "$SOC_VERSION"

echo '[310P] Compiling Torch extension'
cmake -S . -B extension-build -DCMAKE_BUILD_TYPE=Release \
    -DASCEND_HOME_PATH="$cann" -DSOC_VERSION="$SOC_VERSION" \
    -DPYTHON_EXECUTABLE="$python" \
    -DPYTHON_INCLUDE_PATH="$("$python" -c 'import sysconfig; print(sysconfig.get_path("include"))')" \
    -DCMAKE_PREFIX_PATH="$("$python" -m pybind11 --cmakedir)" \
    -DTORCH_NPU_PATH="$("$python" -c 'import importlib.util, pathlib; print(pathlib.Path(importlib.util.find_spec("torch_npu").origin).parent)')" \
    -DCMAKE_INSTALL_PREFIX="$root/vllm_ascend"
cmake --build extension-build --parallel "$jobs" --target vllm_ascend_C
cmake --install extension-build

echo '[310P] Compiling mixed192-serve and ReplaySSM SD'
bash scripts/build_310p_dflash_ops.sh "$cann" "$jobs" mixed192-serve
