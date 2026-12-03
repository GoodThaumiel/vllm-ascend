// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>

namespace hidden_norm {
constexpr uint32_t WIDTH = 2048;
constexpr uint32_t VEC_FLOATS = 64;
constexpr uint32_t BLOCK_FLOATS = 8;
constexpr uint32_t FIRST_PARTIALS = WIDTH / BLOCK_FLOATS;
constexpr uint32_t SECOND_PARTIALS = FIRST_PARTIALS / BLOCK_FLOATS;

// Each UB allocation has a length divisible by the M200 copy block.
constexpr uint32_t UbBytes(uint32_t tileRows, bool residual)
{
    return tileRows * WIDTH * (residual ? 4 : 2) + (tileRows * WIDTH + WIDTH) * 4 +
        (tileRows == 8 ? tileRows * WIDTH * 4 : 0) +
        tileRows * (FIRST_PARTIALS + SECOND_PARTIALS + BLOCK_FLOATS + 3) * 4;
}
} // namespace hidden_norm
