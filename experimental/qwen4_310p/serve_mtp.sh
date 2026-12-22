#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# neusemi Qwen4-35B-A3B-w8a8, 310P3 MRv1, local prefix caching.
set -euo pipefail
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$root"
export VLLM_USE_V2_MODEL_RUNNER=0
export ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES:-0,1}
export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}"

MODEL=${MODEL:-/data/models/Qwen4-35B-A3B-w8a8}
TOKENIZER=${TOKENIZER:-/data/models/Qwen4-35B-A3B-tokenizer/tokenizer-compat}
K=${K:-3}
if [[ ! "$K" =~ ^[1-7]$ ]]; then
    echo "K must be a draft count from 1 to 7" >&2
    exit 2
fi
has_operator() {
    local project=$1 name=$2
    [[ -f "experimental/$project/build/$name" ||
       -f "experimental/$project/build-c921/$name" ||
       -f "vllm_ascend/_310p/_operator_libs/$name" ]]
}

if ! has_operator replayssm_sd_310p_ascendc libreplayssm_sd_310p_torch.so; then
    echo "Missing ReplaySSM SD library. See experimental/qwen4_310p/MTP.md" >&2
    exit 1
fi

C=${C:-4}
MNBT=${MNBT:-1024}
runtime=(--enforce-eager)
if [[ ${EAGER:-0} == 0 ]]; then
    config=$(python3 - "$K" "$C" "$MNBT" "${CAPTURE_BATCHES:-1,2,4,8,16,32,48,64}" <<'PYGRAPH'
import json,sys
k,c,limit = map(int,sys.argv[1:4])
sizes = sorted({b*(k+1) for b in map(int,sys.argv[4].split(",")) if 0 < b <= c and b*(k+1) <= limit})
if not sizes:
    raise SystemExit("No complete decode batch fits C and MNBT")
print(json.dumps({"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":sizes}))
PYGRAPH
)
    runtime=(--compilation-config "$config")
fi

spec="{\"method\":\"mtp\",\"num_speculative_tokens\":$K}"
if [[ -n ${DFLASH2_MODEL:-} ]]; then
    if ! has_operator dflash_310p_ascendc libdflash_310p_torch.so; then
        echo "Missing DFlash library. See experimental/qwen4_310p/DFLASH2.md" >&2
        exit 1
    fi
    spec=$(python3 - "$DFLASH2_MODEL" "$K" <<'PYSPEC'
import json,sys
print(json.dumps(dict(method="dflash", model=sys.argv[1], num_speculative_tokens=int(sys.argv[2]),
                      draft_tensor_parallel_size=2, draft_sample_method="greedy")))
PYSPEC
)
    runtime+=(--hf-overrides '{"aux_hidden_state":"hc_mix"}')
fi

extra='{"replayssm_sd":true,"prefill_gdn_flat_cat":true,"prefill_gdn_index_ops":true,"prefill_qkvz_pad_row":true,"prefill_attn_q_norm":true,"prefill_moe_route_metadata":true}'
if [[ ${DFLASH_AUDIT:-0} == 1 && -n ${DFLASH2_MODEL:-} ]]; then
    extra=${extra%\}}',"dflash_precision_audit":true}'
fi

exec vllm serve "$MODEL" --tokenizer "$TOKENIZER" \
    --host "${HOST:-127.0.0.1}" --port "${PORT:-18083}" --served-model-name q4 \
    --tensor-parallel-size 2 --quantization ascend --dtype float16 \
    --language-model-only --mamba-cache-dtype float16 --mamba-ssm-cache-dtype float16 \
    --enable-prefix-caching --mamba-cache-mode align --block-size 768 \
    "${runtime[@]}" --no-async-scheduling \
    --max-model-len 4200 --max-num-batched-tokens "$MNBT" --max-num-seqs "$C" \
    --gpu-memory-utilization "${UTIL:-0.90}" \
    --speculative-config "$spec" \
    --replayssm-buffer-len 16 \
    --additional-config "$extra"
