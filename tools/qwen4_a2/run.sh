#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
cd "$(dirname "$0")"
site=$(realpath ../../build/q4a2/site)
test -f "$site/vllm_ascend/_build_info.py" || { echo 'Build the A2 plugin first' >&2; exit 1; }
export PYTHONPATH="$site${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_WORKER_MULTIPROC_METHOD=spawn HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export VLLM_HOST_IP=127.0.0.1
exec python3 launch.py "$@"
