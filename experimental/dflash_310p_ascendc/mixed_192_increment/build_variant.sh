#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

if [[ $# -ne 2 ]]; then
    printf 'Usage: %s {wy-rhs-layout|wy-raw-input|moe-exact-prequant} OUTPUT_ROOT\n' "$0" >&2
    exit 2
fi

variant=$1
case "$variant" in
    wy-rhs-layout|wy-raw-input)
        project=experimental/chunk_gdr_310p_ascendc
        target=replayssm_310p_compute_wy
        options=(
            -DREPLAYSSM_WY_PAIRED=ON
            -DREPLAYSSM_WY_GRAM_SINGLE_STAGING=ON
            -DREPLAYSSM_WY_REUSE_GRAM_PER_KEY_HEAD=ON
            -DREPLAYSSM_WY_BATCH_SOLVE_COLUMNS=ON
            -DREPLAYSSM_WY_REUSE_BETA_BROADCAST=ON
            -DREPLAYSSM_WY_SOLVE_SUFFIX=ON
        )
        if [[ "$variant" == wy-rhs-layout ]]; then
            options+=(-DREPLAYSSM_WY_RHS_PAD_FLOATS=8)
        else
            options+=(-DREPLAYSSM_WY_RAW_INPUT=ON)
        fi
        ;;
    moe-exact-prequant)
        project=experimental/gmm_310p_ascendc
        target=replayssm_310p_gmm1_exact_torch
        options=(-DREPLAYSSM_BUILD_GMM1_EXACT_PREQUANT=ON)
        ;;
    *)
        printf 'Unknown candidate: %s\n' "$variant" >&2
        exit 2
        ;;
esac

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo=$(git -C "$here" rev-parse --show-toplevel)
base=f5645c15e96ca17d7f8703bc5ff1b2d7e41e4bfb
cann=${CANN:-/usr/local/Ascend/cann-9.2.1}
mkdir -p -- "$2"
result=$(cd -- "$2" && pwd)/"$variant"
mkdir -- "$result"
src="$result/source"
mkdir -- "$src"

git -C "$repo" archive "$base" "$project" | tar -xf - -C "$src"
# Treat the archive as an isolated source tree even if OUTPUT_ROOT is inside the repo.
git init -q "$src"
git -C "$src" apply "$here/$variant.patch"

cmake -S "$src/$project" -B "$result/build" \
    -DSOC_VERSION=Ascend310P3 -DCMAKE_BUILD_TYPE=Release \
    -DASCEND_CANN_PACKAGE_PATH="$cann" "${options[@]}"
cmake --build "$result/build" --target "$target" -j1
printf 'Built %s\n' "$result/build/lib$target.so"
