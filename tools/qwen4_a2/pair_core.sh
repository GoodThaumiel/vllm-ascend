#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Install the verified offline git archive into a private Python directory.
set -euo pipefail
archive=$(realpath "${1:?Provide the offline vllm-65ada0c40.tar.gz}")
cd "$(dirname "$0")/../.."
out=$PWD/build/q4a2
test -f "$out/site/vllm_ascend/_build_info.py" || { echo "Build the A2 plugin first" >&2; exit 1; }
digest=ae86e01b778e3f25dc78dd366c40c169956f45f9f19964313051de25587f054d
printf '%s  %s\n' "$digest" "$archive" | sha256sum -c -
work=$(mktemp -d "$out/engine.XXXXXXXX")
tar -xzf "$archive" -C "$work"
src=$work/vllm-65ada0c40
# git archive lacks .git metadata. The checksum above pins the same source
# as the empty-backend distribution shipped in the reference image.
VLLM_TARGET_DEVICE=empty VLLM_VERSION_OVERRIDE=0.1.dev1+g65ada0c40.empty CARGO_NET_OFFLINE=true \
    python3 -m pip install --no-index --no-deps --no-build-isolation --target "$work/site" "$src"
test -f "$work/site/vllm/v1/core/kv_cache_planning.py"
PYTHONPATH="$work/site${PYTHONPATH:+:$PYTHONPATH}" python3 tools/qwen4_a2/doctor.py
ln -sfnT "$work/site" "$out/core"
echo "Only tools/qwen4_a2/run.sh selects the new private vLLM core."
