// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>

namespace prefill_route {
constexpr uint32_t EXPERTS = 256;
constexpr uint32_t TOP_K = 8;
constexpr uint32_t MAX_TOKENS = 8192;
constexpr uint32_t TILE_TOKENS = 256;
constexpr uint32_t STATUS_STRIDE = 8;
} // namespace prefill_route
