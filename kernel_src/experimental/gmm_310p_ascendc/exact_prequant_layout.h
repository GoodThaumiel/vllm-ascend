// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>

namespace gmm1_exact {
constexpr uint32_t kRows = 912;
constexpr uint32_t kWidth = 2048;
constexpr uint32_t kDmaBlockBytes = 32;
// Each tile owns a full DMA block of FP32 scales.
constexpr uint32_t kTileRows = kDmaBlockBytes / sizeof(float);
constexpr uint32_t kTileCount = kRows / kTileRows;
constexpr uint32_t kTileElements = kTileRows * kWidth;
constexpr uint32_t kHalfBytes = sizeof(uint16_t);
constexpr uint32_t kHalfBlock = kDmaBlockBytes / kHalfBytes;
constexpr uint32_t kHalfVector = 128;
constexpr uint32_t kFoldedWidth = kWidth / kHalfBlock;
constexpr uint32_t kReducedElements = kTileRows * kFoldedWidth;
constexpr uint32_t kMaxElements = 2 * kTileRows;
constexpr uint32_t kScratchBytes = kTileElements * (2 * kHalfBytes + sizeof(float) + sizeof(int8_t)) +
                                   (kReducedElements + kMaxElements) * kHalfBytes +
                                   kTileRows * sizeof(float);
static_assert(kRows % kTileRows == 0 && kFoldedWidth == kHalfVector);
static_assert(kScratchBytes % kDmaBlockBytes == 0);
} // namespace gmm1_exact
