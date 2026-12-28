// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <stdint.h>

constexpr int64_t WY_CHUNK_SIZE = 64;
constexpr int64_t WY_MAX_HEAD_DIM = 128;
#ifdef REPLAYSSM_WY_RAW_INPUT
constexpr uint32_t WY_RAW_TABLE_ALIGNMENT = 32;
constexpr uint32_t WY_MAX_RAW_CHUNKS = 256;
struct WyRawChunk {
  uint32_t inputStart;
  uint32_t rows;
};
static_assert(sizeof(WyRawChunk) == 8);
#endif
constexpr uint32_t WY_LOCAL_WORKSPACE_BYTES = 32 * 1024;
#ifdef REPLAYSSM_WY_TRIM_PADDED_SOLVE
constexpr uint32_t WY_MAX_TRIM_CHUNKS = 512;
constexpr uint32_t WY_CHUNK_ROWS_ALIGNMENT = 32;
#endif
// The two FP16 Cube input slices and the FP32 snapshot retain v24's stride.
constexpr uint32_t WY_PER_CORE_WORKSPACE_BYTES =
    2 * WY_CHUNK_SIZE * WY_MAX_HEAD_DIM * sizeof(uint16_t) +
    WY_CHUNK_SIZE * WY_CHUNK_SIZE * sizeof(float);

#pragma pack(push, 1)
struct WyLaunchTiling {
  int64_t batch;
  int64_t seqlen;
  int64_t kNumHead;
  int64_t vNumHead;
  int64_t kHeadDim;
  int64_t vHeadDim;
  int64_t chunkSize;
  int64_t numChunks;
  int64_t groupSize;
  int64_t totalTasks;
  uint32_t localWorkspaceSize;
  uint32_t perCoreWorkspaceBytes;
  uint32_t usedCoreNum;
  uint64_t workspaceOffset;
#ifdef REPLAYSSM_WY_RAW_INPUT
  uint32_t rawChunkOffset;
#endif
#ifdef REPLAYSSM_WY_TRIM_PADDED_SOLVE
  uint32_t chunkRowsOffset;
#endif
};
#pragma pack(pop)
#if defined(REPLAYSSM_WY_TRIM_PADDED_SOLVE) || defined(REPLAYSSM_WY_RAW_INPUT)
static_assert(sizeof(WyLaunchTiling) == 104);
#else
static_assert(sizeof(WyLaunchTiling) == 100);
#endif
