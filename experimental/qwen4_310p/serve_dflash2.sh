#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
export K=${K:-7}
export CAPTURE_BATCHES=${CAPTURE_BATCHES:-1,2,4}
export DFLASH2_MODEL=${DRAFT:-/data/models/Qwen4-35B-A3B-speculator.dflash2}
if [[ ! -s "$DFLASH2_MODEL/config.json" ]]; then
    echo "Set DRAFT to the local RadixArk, incoai or RedHatAI Qwen4-35B-A3B DFlash2 directory" >&2
    exit 1
fi
DFLASH2_MODEL=$(cd "$DFLASH2_MODEL" && pwd)
exec bash "$(dirname "${BASH_SOURCE[0]}")/serve_mtp.sh"
