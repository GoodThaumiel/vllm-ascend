#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
cd "$(dirname "$0")"
if [[ ${1:-} == refresh ]]; then
    exec python3 refresh.py
fi
layout=q4a2
unset Q4_A3_LAYOUT
if [[ ${1:-} == full && " $* " != *" --b4-v3 "* ]]; then
    prev=
    for arg in "$@"; do
        if [[ "$arg" == --tp=2 || ( "$prev" == --tp && "$arg" == 2 ) ]]; then
            layout=q4a3
            export Q4_A3_LAYOUT=1
        fi
        prev="$arg"
    done
fi
site=$(realpath "../../build/$layout/site")
test -f "$site/vllm_ascend/_build_info.py" || { echo 'Build the selected plugin first' >&2; exit 1; }
if [[ "$layout" == q4a2 && -d ../../build/q4a2/core/vllm ]]; then
    core=$(realpath ../../build/q4a2/core)
    export PYTHONPATH="$core${PYTHONPATH:+:$PYTHONPATH}"
    export PATH="$core/bin:$PATH"
fi
export PYTHONPATH="$site${PYTHONPATH:+:$PYTHONPATH}"
if [[ ${1:-} == doctor ]]; then
    exec python3 doctor.py
fi
export VLLM_WORKER_MULTIPROC_METHOD=spawn HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export VLLM_HOST_IP=127.0.0.1
if [[ ${1:-} == qsa-pack-micro ]]; then
    shift
    exec python3 qsa_pack_micro.py "$@"
fi
if [[ ${1:-} == qsa-wide-micro ]]; then
    shift
    exec python3 qsa_wide_micro.py "$@"
fi
if [[ ${1:-} == qsa-micro ]]; then
    shift
    exec python3 qsa_micro.py "$@"
fi
if [[ ${1:-} == qsa-compare ]]; then
    shift
    exec python3 layer_profile.py --qsa-decode --lengths 4096 --batches 8 1 4 16 32 --steps 8 --repeats 4 "$@"
fi
if [[ ${1:-} == mrv2 ]]; then
    shift
    exec python3 layer_profile.py --mrv2 "$@"
fi
if [[ ${1:-} == layers ]]; then
    shift
    exec python3 layers.py "$@"
fi
exec python3 launch.py "$@"
