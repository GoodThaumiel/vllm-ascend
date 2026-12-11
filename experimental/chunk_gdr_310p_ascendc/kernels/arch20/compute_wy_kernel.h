/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef CHUNK_GATED_DELTA_RULE_COMPUTE_WY_ARCH20_KERNEL_H
#define CHUNK_GATED_DELTA_RULE_COMPUTE_WY_ARCH20_KERNEL_H

#include "kernel_operator.h"
#include "../chunk_gated_delta_rule_compute_wy_tiling_data.h"

#include "compute_wy_cube.h"
#include "compute_wy_lambda_table.h"
#ifdef REPLAYSSM_WY_BLOCKED_SOLVE
#include "compute_wy_block_cube.h"
#endif

namespace ChunkGatedDeltaRuleComputeWy {

using namespace AscendC;

constexpr uint32_t FIXED_CHUNK_SIZE = 64;
constexpr uint32_t ATTEN_ELEMS = FIXED_CHUNK_SIZE * FIXED_CHUNK_SIZE;
constexpr uint32_t BLOCK_BYTES = 32;
constexpr uint32_t HALF_PER_BLOCK = BLOCK_BYTES / sizeof(half);
constexpr uint32_t FLOAT_PER_BLOCK = BLOCK_BYTES / sizeof(float);
constexpr uint32_t FLOAT_VEC_LEN = 64;
#ifdef REPLAYSSM_WY_REUSE_BETA_BROADCAST
constexpr bool REUSE_BETA_BROADCAST = true;
#else
constexpr bool REUSE_BETA_BROADCAST = false;
#endif
#ifdef REPLAYSSM_WY_BATCH_SOLVE_COLUMNS
constexpr uint32_t SOLVE_COLUMN_BATCH = 8;
#else
constexpr uint32_t SOLVE_COLUMN_BATCH = 1;
#endif
static_assert(FIXED_CHUNK_SIZE % SOLVE_COLUMN_BATCH == 0);
static_assert(SOLVE_COLUMN_BATCH * FIXED_CHUNK_SIZE * FLOAT_PER_BLOCK <= ATTEN_ELEMS);
#ifdef REPLAYSSM_WY_SOLVE_SUFFIX
// Coefficients are stored in column groups. Within each group, every column
// keeps the rows at and below the first column of that group.
constexpr uint32_t SOLVE_GATHER_ELEMS = FIXED_CHUNK_SIZE * (FIXED_CHUNK_SIZE + SOLVE_COLUMN_BATCH) / 2;
#else
constexpr uint32_t SOLVE_GATHER_ELEMS = SOLVE_COLUMN_BATCH * FIXED_CHUNK_SIZE;
#endif
// Must match host tiling. 310P UB is 192KB; K/V=128 fits because the solve runs
// in two passes (W then U) with a single RHS resident, K staged through tmpBuf_,
// and V loaded only in pass 2 (~178KB peak instead of ~242KB).
constexpr uint32_t MAX_SAFE_HEAD_DIM = 128;
constexpr uint32_t T_SOLVE_BLOCK = 16;
constexpr float SPLIT_MIX_SCALE = 128.0f;
// Gate for the scalar fp32 fallback. The old 0.75 bound was chosen "for ample
// headroom" but sends realistic chunks (row sums of |βK·Kᵀ⊙Λ| routinely exceed
// 1) down a 2016-serial-Axpy path that costs ~60us/RHS — measured as ~85% of
// the whole op. fp16 headroom through the blocked-T prefix products tolerates
// far more; 2.5 keeps pathological chunks (and NaN) on the exact fp32 path and
// is validated by the 9-shape adversarial cosine battery.
constexpr float FP32_FS_ROW_SUM_THRESHOLD = 2.5f;

__aicore__ inline uint32_t AlignUp(uint32_t value, uint32_t align) { return (value + align - 1) / align * align; }
__aicore__ inline uint16_t BytesToBlocks(uint32_t bytes) { return static_cast<uint16_t>(AlignUp(bytes, BLOCK_BYTES) / BLOCK_BYTES); }

template <HardEvent event>
__aicore__ inline void SyncEvent(HardEvent evt) {
  event_t eventId = static_cast<event_t>(GetTPipePtr()->FetchEventID(evt));
  SetFlag<event>(eventId);
  WaitFlag<event>(eventId);
}

class KernelComputeWy {
 public:
  __aicore__ inline void Init(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta, GM_ADDR qKernel,
                              GM_ADDR kKernel, GM_ADDR wKernel, GM_ADDR uKernel, GM_ADDR gKernel, GM_ADDR workspace,
                              const ChunkGatedDeltaRuleComputeWyTilingData* tiling, TPipe* pipe, GM_ADDR chunkRows) {
    valid_ = false;
    pipe_ = pipe;
    batch_ = static_cast<uint32_t>(tiling->launch.batch);
    seqlen_ = static_cast<uint32_t>(tiling->launch.seqlen);
    kNumHead_ = static_cast<uint32_t>(tiling->launch.kNumHead);
    vNumHead_ = static_cast<uint32_t>(tiling->launch.vNumHead);
    kHeadDim_ = static_cast<uint32_t>(tiling->launch.kHeadDim);
    vHeadDim_ = static_cast<uint32_t>(tiling->launch.vHeadDim);
    chunkSize_ = static_cast<uint32_t>(tiling->launch.chunkSize);
    numChunks_ = static_cast<uint32_t>(tiling->launch.numChunks);
    localWorkspaceSize_ = tiling->launch.localWorkspaceSize;
    perCoreWorkspaceBytes_ = tiling->launch.perCoreWorkspaceBytes;
    usedCoreNum_ = tiling->launch.usedCoreNum == 0 ? 1 : tiling->launch.usedCoreNum;
    if (kNumHead_ == 0 || vNumHead_ == 0) {
      return;
    }
    headGroups_ = vNumHead_ / kNumHead_;
    alignK_ = AlignUp(kHeadDim_, HALF_PER_BLOCK);
    alignV_ = AlignUp(vHeadDim_, HALF_PER_BLOCK);
    chunkKElems_ = FIXED_CHUNK_SIZE * alignK_;
    chunkVElems_ = FIXED_CHUNK_SIZE * alignV_;
    if (chunkSize_ != FIXED_CHUNK_SIZE || headGroups_ == 0) {
      return;
    }
    if (headGroups_ * kNumHead_ != vNumHead_) {
      return;
    }
    if (kHeadDim_ > MAX_SAFE_HEAD_DIM || vHeadDim_ > MAX_SAFE_HEAD_DIM) {
      return;
    }

    qGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(q));
    kGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(k));
    vGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(v));
    gGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(g));
    betaGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(beta));
    qKernelGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(qKernel));
    kKernelGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(kKernel));
    wKernelGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(wKernel));
    uKernelGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(uKernel));
    gKernelGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(gKernel));

    const uint32_t localWsBytes = localWorkspaceSize_ == 0 ? (32 * 1024) : localWorkspaceSize_;
    pipe_->InitBuffer(mmLocalWsBuf_, localWsBytes);
    cubeGemm_.Init(&tiling->mmAttn, &tiling->mmSquare, &tiling->mmApplyU, &tiling->mmApplyW, pipe_,
                   mmLocalWsBuf_.Get<uint8_t>(), localWsBytes, workspace, tiling->launch.workspaceOffset,
                   perCoreWorkspaceBytes_, usedCoreNum_, kHeadDim_, vHeadDim_);
#ifdef REPLAYSSM_WY_BLOCKED_SOLVE
    blockCube_.Init(pipe_);
#endif

    uint32_t maxAlign = (alignK_ > alignV_ ? alignK_ : alignV_);
    if (maxAlign < FIXED_CHUNK_SIZE) {
      maxAlign = FIXED_CHUNK_SIZE;
    }
    maxAlign_ = maxAlign;
    // Explicit-T UB layout (fits K=V=128 in 192KB):
    //  - qHalfBuf_: βK gram operand + A/T staging (two 8KB half regions:
    //    [0:4096) packed A, [4096:8192) T's B-operand halves) + Q/K passthrough.
    //    Sized >= 8192 halves even at head dim 64 for the second region.
    //  - halfBuf_:  K gram operand, R-half staging, and (reinterpreted as float)
    //    the 64x64 C scratch for the T-build applies.
    //  - tmpBuf_:   K fp32 slices, gram acc, Λ mat, then T fp32 during the solve.
    //  - rhsBuf_:   the single resident fp32 RHS (γβK for W, then βV for U).
    const uint32_t qHalfElems = FIXED_CHUNK_SIZE * (maxAlign < 2 * FIXED_CHUNK_SIZE ? 2 * FIXED_CHUNK_SIZE : maxAlign);
    pipe_->InitBuffer(qHalfBuf_, qHalfElems * sizeof(half));
    // halfBuf_ doubles (reinterpreted as fp32) as the 64x64 C scratch of the
    // T-build applies — that role needs ATTEN_ELEMS*4 bytes regardless of head
    // dim. At head dim 64 the natural size is only 8KB and the matmul C-write
    // clobbered rhsBuf_ (the cos=0.16/0.21 failures on K=V=64 shapes whenever
    // those tasks took the explicit-T fast path).
    {
      uint32_t halfBytes = FIXED_CHUNK_SIZE * maxAlign * static_cast<uint32_t>(sizeof(half));
      const uint32_t cScratchBytes = ATTEN_ELEMS * static_cast<uint32_t>(sizeof(float));
      if (halfBytes < cScratchBytes) halfBytes = cScratchBytes;
      pipe_->InitBuffer(halfBuf_, halfBytes);
    }
    pipe_->InitBuffer(rhsBuf_, FIXED_CHUNK_SIZE * (maxAlign + REPLAYSSM_WY_RHS_PAD_FLOATS) * sizeof(float));
#ifdef REPLAYSSM_WY_PAIRED
    pipe_->InitBuffer(pairedRhsBuf_, FIXED_CHUNK_SIZE * (maxAlign + REPLAYSSM_WY_RHS_PAD_FLOATS) * sizeof(float));
#endif
    // Dedicated output staging: W/U casts land here so their MTE3 stores drain
    // underneath the next phase instead of serializing on halfBuf_.
    pipe_->InitBuffer(storeBuf_, FIXED_CHUNK_SIZE * maxAlign * sizeof(half));
    pipe_->InitBuffer(attnBuf_, ATTEN_ELEMS * sizeof(float));
    // +8 floats: slot FIXED_CHUNK_SIZE holds the Lambda mask sentinel (see BuildLambdaTable).
    pipe_->InitBuffer(gBuf_, (FIXED_CHUNK_SIZE + 8) * sizeof(float));
    pipe_->InitBuffer(expGBuf_, FIXED_CHUNK_SIZE * sizeof(float));
    // 64x64 fp32 scratch: per-slice K staging, gram acc, Lambda mat, then T.
    // (Keeping it 64-wide is what lets K=V=128 fit in UB next to the matmul
    // library's own allocations.)
    pipe_->InitBuffer(tmpBuf_, ATTEN_ELEMS * sizeof(float));
    pipe_->InitBuffer(rowBuf_, FIXED_CHUNK_SIZE * sizeof(float));
    pipe_->InitBuffer(negABuf_, FIXED_CHUNK_SIZE * sizeof(float));
    pipe_->InitBuffer(lamOffBuf_, ATTEN_ELEMS * sizeof(uint32_t));
    pipe_->InitBuffer(gOffBuf_, FIXED_CHUNK_SIZE * sizeof(uint32_t));
    pipe_->InitBuffer(betaOffBuf_, FIXED_CHUNK_SIZE * sizeof(uint32_t));
    pipe_->InitBuffer(lane0OffBuf_, SOLVE_GATHER_ELEMS * sizeof(uint32_t));
    pipe_->InitBuffer(betaHalfBuf_, FIXED_CHUNK_SIZE * sizeof(half));
#ifdef REPLAYSSM_WY_TRIM_PADDED_SOLVE
    if (chunkRows != nullptr) {
      const uint32_t bytes = AlignUp(batch_ * numChunks_ * sizeof(uint32_t), WY_CHUNK_ROWS_ALIGNMENT);
      GlobalTensor<uint32_t> rowsGm;
      rowsGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(chunkRows));
      pipe_->InitBuffer(chunkRowsBuf_, bytes);
      DataCopy(chunkRowsBuf_.Get<uint32_t>(), rowsGm, bytes / sizeof(uint32_t));
      SyncEvent<HardEvent::MTE2_S>(HardEvent::MTE2_S);
      trimPaddedSolve_ = true;
    }
#else
    (void)chunkRows;
#endif
#ifdef REPLAYSSM_WY_RAW_INPUT
    if (chunkRows != nullptr) {
      const uint32_t bytes = AlignUp(numChunks_ * sizeof(WyRawChunk), WY_RAW_TABLE_ALIGNMENT);
      pipe_->InitBuffer(rawChunksBuf_, bytes);
      GlobalTensor<uint32_t> table;
      table.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(chunkRows), bytes / sizeof(uint32_t));
      DataCopy(rawChunksBuf_.Get<uint32_t>(), table, bytes / sizeof(uint32_t));
      SyncEvent<HardEvent::MTE2_S>(HardEvent::MTE2_S);
      rawInput_ = true;
    }
#endif
    BuildLambdaTable();
    BuildColumnGatherTables();
    valid_ = true;
  }

  // Byte-offset table for the Lambda row-broadcast Gather, built once per kernel launch.
  // off[i][j] = &a[i] for j < i (strict lower), else &a[FIXED_CHUNK_SIZE] which holds a
  // large negative sentinel, so Exp() drives those lanes to 0. This folds the triangular
  // mask into the gather and costs no extra vector op per task.
  __aicore__ inline void BuildLambdaTable() {
    // Table is compile-time GM constant data; one 16KB MTE2 burst replaces the
    // 4096-iteration scalar SetValue loop every core paid on every launch.
    GlobalTensor<uint32_t> tabGm;
    tabGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(const_cast<__gm__ uint32_t*>(WY_LAMBDA_OFF_TABLE)));
    DataCopy(lamOffBuf_.Get<uint32_t>(), tabGm, ATTEN_ELEMS);
    SyncEvent<HardEvent::MTE2_S>(HardEvent::MTE2_S);
    gBuf_.Get<float>().SetValue(FIXED_CHUNK_SIZE, -1.0e20f);
  }

  // g and beta arrive as [64, vNumHead] blocks; we need one strided column. Byte-offset
  // tables let a single Gather extract it, so the column never round-trips through the
  // scalar unit. numHeads is fixed for the launch, so these are built once.
  __aicore__ inline void BuildColumnGatherTables() {
    LocalTensor<uint32_t> gOff = gOffBuf_.Get<uint32_t>();
    LocalTensor<uint32_t> betaOff = betaOffBuf_.Get<uint32_t>();
    LocalTensor<uint32_t> lane0 = lane0OffBuf_.Get<uint32_t>();
    for (uint32_t i = 0; i < FIXED_CHUNK_SIZE; ++i) {
      gOff.SetValue(i, i * vNumHead_ * static_cast<uint32_t>(sizeof(float)));
      betaOff.SetValue(i, i * vNumHead_ * static_cast<uint32_t>(sizeof(half)));
#ifndef REPLAYSSM_WY_SOLVE_SUFFIX
      for (uint32_t colInBatch = 0; colInBatch < SOLVE_COLUMN_BATCH; ++colInBatch) {
        lane0.SetValue(colInBatch * FIXED_CHUNK_SIZE + i,
                       (i * FIXED_CHUNK_SIZE + colInBatch) * static_cast<uint32_t>(sizeof(float)));
      }
#endif
    }
#ifdef REPLAYSSM_WY_SOLVE_SUFFIX
    uint32_t index = 0;
    for (uint32_t group = 0; group < FIXED_CHUNK_SIZE; group += SOLVE_COLUMN_BATCH) {
      for (uint32_t col = 0; col < SOLVE_COLUMN_BATCH; ++col) {
        for (uint32_t row = group; row < FIXED_CHUNK_SIZE; ++row) {
          lane0.SetValue(index++, (row * FIXED_CHUNK_SIZE + col) * static_cast<uint32_t>(sizeof(float)));
        }
      }
    }
    SyncEvent<HardEvent::S_V>(HardEvent::S_V);
#endif
  }

  __aicore__ inline void Process() {
    if (!valid_) {
      return;
    }
    if (chunkSize_ != FIXED_CHUNK_SIZE || headGroups_ == 0 || kNumHead_ == 0 ||
        headGroups_ * kNumHead_ != vNumHead_) {
      return;
    }
    const uint32_t blockIdx = GetBlockIdx();
    const uint32_t blockNum = usedCoreNum_;
    if (blockIdx >= blockNum) {
      return;
    }
#ifdef REPLAYSSM_WY_REUSE_GRAM_PER_KEY_HEAD
    const uint64_t keyTasks = static_cast<uint64_t>(batch_) * kNumHead_ * numChunks_;
    // Keep the original partition if grouping would leave active cores idle.
    if (headGroups_ > 1 && keyTasks >= blockNum) {
      for (uint64_t task = blockIdx; task < keyTasks; task += blockNum) {
        const uint32_t chunkIdx = static_cast<uint32_t>(task % numChunks_);
        const uint32_t headTask = static_cast<uint32_t>(task / numChunks_);
        const uint32_t kHeadIdx = headTask % kNumHead_;
        const uint32_t batchIdx = headTask / kNumHead_;
        const uint32_t firstValueHead = kHeadIdx * headGroups_;
        for (uint32_t head = 0; head < headGroups_; ++head) {
          ProcessOneTask<true>(batchIdx, kHeadIdx, firstValueHead + head, chunkIdx, head == 0);
        }
      }
      return;
    }
#endif
    const uint64_t totalTasks = static_cast<uint64_t>(batch_) * vNumHead_ * numChunks_;
    for (uint64_t task = blockIdx; task < totalTasks; task += blockNum) {
      const uint32_t chunkIdx = static_cast<uint32_t>(task % numChunks_);
      const uint32_t tmp = static_cast<uint32_t>(task / numChunks_);
      const uint32_t vHeadIdx = tmp % vNumHead_;
      const uint32_t batchIdx = tmp / vNumHead_;
      const uint32_t kHeadIdx = vHeadIdx / headGroups_;
      ProcessOneTask<false>(batchIdx, kHeadIdx, vHeadIdx, chunkIdx, vHeadIdx % headGroups_ == 0);
    }
  }

 private:
  __aicore__ inline uint32_t ReadRows() const {
#ifdef REPLAYSSM_WY_RAW_INPUT
    return currentReadRows_;
#else
    return FIXED_CHUNK_SIZE;
#endif
  }
  __aicore__ inline uint32_t InputTokenStart(uint32_t paddedTokenStart) const {
#ifdef REPLAYSSM_WY_RAW_INPUT
    if (rawInput_) {
      return currentInputStart_;
    }
#endif
    return paddedTokenStart;
  }
  template <typename T>
  __aicore__ inline void PadInputRows(LocalTensor<T> dst, uint32_t rowWidth) const {
#ifdef REPLAYSSM_WY_RAW_INPUT
    if (currentReadRows_ < FIXED_CHUNK_SIZE) {
      SyncEvent<HardEvent::MTE2_V>(HardEvent::MTE2_V);
      Duplicate(dst[currentReadRows_ * rowWidth], static_cast<T>(0),
                (FIXED_CHUNK_SIZE - currentReadRows_) * rowWidth);
      PipeBarrier<PIPE_V>();
    }
#endif
  }
  __aicore__ inline uint64_t BthdOffset(uint32_t b, uint32_t t, uint32_t h, uint32_t d, uint32_t numHeads,
                                        uint32_t headDim) const {
    return ((static_cast<uint64_t>(b) * seqlen_ + InputTokenStart(t)) * numHeads + h) * headDim + d;
  }
  __aicore__ inline uint64_t BhtdOffset(uint32_t b, uint32_t h, uint32_t t, uint32_t d, uint32_t numHeads,
                                        uint32_t headDim) const {
    return ((static_cast<uint64_t>(b) * numHeads + h) * seqlen_ + t) * headDim + d;
  }
  __aicore__ inline uint64_t BhtOffset(uint32_t b, uint32_t h, uint32_t t, uint32_t numHeads) const {
    return (static_cast<uint64_t>(b) * numHeads + h) * seqlen_ + t;
  }
  __aicore__ inline void LoadBthdChunk(GlobalTensor<half> srcGm, LocalTensor<half> dstLocal, uint32_t b,
                                       uint32_t tokenStart, uint32_t headIdx, uint32_t numHeads, uint32_t headDim,
                                       uint32_t alignDim) const {
    const uint32_t rowBytes = headDim * sizeof(half);
    const uint32_t srcRowStrideBytes = numHeads * headDim * sizeof(half);
    const uint32_t dstRowStrideBytes = alignDim * sizeof(half);
    const uint64_t base = BthdOffset(b, tokenStart, headIdx, 0, numHeads, headDim);
    const uint16_t dstStrideBlocks =
        (alignDim > headDim) ? BytesToBlocks(dstRowStrideBytes - rowBytes) : static_cast<uint16_t>(0);
    DataCopyParams copyParams{static_cast<uint16_t>(ReadRows()), BytesToBlocks(rowBytes), BytesToBlocks(srcRowStrideBytes - rowBytes),
                              dstStrideBlocks};
    DataCopy(dstLocal, srcGm[base], copyParams);
    PadInputRows(dstLocal, alignDim);
    if (alignDim > headDim) {
      SyncEvent<HardEvent::MTE2_V>(HardEvent::MTE2_V);
      for (uint32_t row = 0; row < FIXED_CHUNK_SIZE; ++row) {
        Duplicate(dstLocal[row * alignDim + headDim], static_cast<half>(0), alignDim - headDim);
      }
    }
  }
  // Loads columns [d0, d0+dCur) of a [64, headDim] chunk into the same column
  // window of dstLocal (row stride alignDim). d0/dCur must be 16-multiples.
  __aicore__ inline void LoadBthdChunkSlice(GlobalTensor<half> srcGm, LocalTensor<half> dstLocal, uint32_t b,
                                            uint32_t tokenStart, uint32_t headIdx, uint32_t numHeads,
                                            uint32_t headDim, uint32_t alignDim, uint32_t d0, uint32_t dCur) const {
    const uint32_t rowBytes = dCur * sizeof(half);
    const uint32_t srcRowStrideBytes = numHeads * headDim * sizeof(half);
    const uint32_t dstRowStrideBytes = alignDim * sizeof(half);
    const uint64_t base = BthdOffset(b, tokenStart, headIdx, d0, numHeads, headDim);
    DataCopyParams copyParams{static_cast<uint16_t>(ReadRows()), BytesToBlocks(rowBytes),
                              BytesToBlocks(srcRowStrideBytes - rowBytes),
                              BytesToBlocks(dstRowStrideBytes - rowBytes)};
    DataCopy(dstLocal[d0], srcGm[base], copyParams);
#ifdef REPLAYSSM_WY_RAW_INPUT
    // Both feature slices share the same tail rows. Initialize those only once.
    if (d0 == 0) {
      PadInputRows(dstLocal, alignDim);
    }
#endif
  }

  __aicore__ inline void StoreBhtdChunk(GlobalTensor<half> dstGm, LocalTensor<half> srcLocal, uint32_t b,
                                        uint32_t headIdx, uint32_t tokenStart, uint32_t numHeads, uint32_t headDim,
                                        uint32_t alignDim) const {
    const uint32_t rowBytes = headDim * sizeof(half);
    const uint32_t srcRowStrideBytes = alignDim * sizeof(half);
    const uint64_t base = BhtdOffset(b, headIdx, tokenStart, 0, numHeads, headDim);
    const uint16_t srcStrideBlocks =
        (alignDim > headDim) ? BytesToBlocks(srcRowStrideBytes - rowBytes) : static_cast<uint16_t>(0);
    DataCopyParams copyParams{FIXED_CHUNK_SIZE, BytesToBlocks(rowBytes), srcStrideBlocks, 0};
    DataCopy(dstGm[base], srcLocal, copyParams);
  }
  __aicore__ inline void LoadHeadScalarChunk(GlobalTensor<float> srcGm, LocalTensor<float> dstLocal,
                                             LocalTensor<float> scratch, uint32_t scratchElems, uint32_t b,
                                             uint32_t tokenStart, uint32_t headIdx, uint32_t numHeads) {
    const uint32_t span = FIXED_CHUNK_SIZE * numHeads;
    const uint64_t chunkBase = (static_cast<uint64_t>(b) * seqlen_ + InputTokenStart(tokenStart)) * numHeads;
    // Gather table is built for vNumHead_; fall back to the scalar path otherwise.
    if (span <= scratchElems && numHeads == vNumHead_) {
      DataCopyParams copyParams{1, BytesToBlocks(ReadRows() * numHeads * sizeof(float)), 0, 0};
      DataCopy(scratch, srcGm[chunkBase], copyParams);
      PadInputRows(scratch, numHeads);
      SyncEvent<HardEvent::MTE2_V>(HardEvent::MTE2_V);
      Gather(dstLocal, scratch, gOffBuf_.Get<uint32_t>(),
             headIdx * static_cast<uint32_t>(sizeof(float)), FIXED_CHUNK_SIZE);
      // Vector wrote dstLocal; the cumsum below reads it on the scalar unit.
      SyncEvent<HardEvent::V_S>(HardEvent::V_S);
    } else {
      const uint64_t base = chunkBase + headIdx;
      for (uint32_t i = 0; i < FIXED_CHUNK_SIZE; ++i) {
        dstLocal.SetValue(i, srcGm.GetValue(base + static_cast<uint64_t>(i) * numHeads));
      }
    }
    PipeBarrier<PIPE_V>();
  }
  __aicore__ inline void LoadBetaChunk(LocalTensor<float> dstLocal, LocalTensor<half> scratch, uint32_t scratchElems,
                                       uint32_t b, uint32_t tokenStart, uint32_t vHeadIdx) {
    const uint32_t span = FIXED_CHUNK_SIZE * vNumHead_;
    const uint64_t chunkBase = (static_cast<uint64_t>(b) * seqlen_ + InputTokenStart(tokenStart)) * vNumHead_;
    if (span <= scratchElems) {
      DataCopyParams copyParams{1, BytesToBlocks(ReadRows() * vNumHead_ * sizeof(half)), 0, 0};
      DataCopy(scratch, betaGm_[chunkBase], copyParams);
      PadInputRows(scratch, vNumHead_);
      SyncEvent<HardEvent::MTE2_V>(HardEvent::MTE2_V);
      LocalTensor<half> betaHalf = betaHalfBuf_.Get<half>();
      Gather(betaHalf, scratch, betaOffBuf_.Get<uint32_t>(),
             vHeadIdx * static_cast<uint32_t>(sizeof(half)), FIXED_CHUNK_SIZE);
      PipeBarrier<PIPE_V>();
      Cast(dstLocal, betaHalf, RoundMode::CAST_NONE, FIXED_CHUNK_SIZE);
    } else {
      const uint64_t base = chunkBase + vHeadIdx;
      for (uint32_t i = 0; i < FIXED_CHUNK_SIZE; ++i) {
        const half val = betaGm_.GetValue(base + static_cast<uint64_t>(i) * vNumHead_);
        dstLocal.SetValue(i, static_cast<float>(val));
      }
      // Scalar SetValue → vector Brcb/Mul in BroadcastMulRowsFloat.
      SyncEvent<HardEvent::S_V>(HardEvent::S_V);
    }
    PipeBarrier<PIPE_V>();
  }
  __aicore__ inline void LoadKChunk(uint32_t b, uint32_t kHeadIdx, uint32_t tokenStart, LocalTensor<half> kHalf) const {
    LoadBthdChunk(kGm_, kHalf, b, tokenStart, kHeadIdx, kNumHead_, kHeadDim_, alignK_);
    SyncEvent<HardEvent::MTE2_V>(HardEvent::MTE2_V);
  }
  __aicore__ inline void StoreQKKernel(uint32_t b, uint32_t kHeadIdx, uint32_t tokenStart,
                                       LocalTensor<half> qHalf) const {
    LoadBthdChunk(qGm_, qHalf, b, tokenStart, kHeadIdx, kNumHead_, kHeadDim_, alignK_);
    SyncEvent<HardEvent::MTE2_MTE3>(HardEvent::MTE2_MTE3);
#ifdef REPLAYSSM_WY_RAW_INPUT
    if (currentReadRows_ < FIXED_CHUNK_SIZE) {
      SyncEvent<HardEvent::V_MTE3>(HardEvent::V_MTE3);
    }
#endif
    StoreBhtdChunk(qKernelGm_, qHalf, b, kHeadIdx, tokenStart, kNumHead_, kHeadDim_, alignK_);
    SyncEvent<HardEvent::MTE3_MTE2>(HardEvent::MTE3_MTE2);

#ifndef REPLAYSSM_WY_EARLY_K_STORE
    LoadBthdChunk(kGm_, qHalf, b, tokenStart, kHeadIdx, kNumHead_, kHeadDim_, alignK_);
    SyncEvent<HardEvent::MTE2_MTE3>(HardEvent::MTE2_MTE3);
#ifdef REPLAYSSM_WY_RAW_INPUT
    if (currentReadRows_ < FIXED_CHUNK_SIZE) {
      SyncEvent<HardEvent::V_MTE3>(HardEvent::V_MTE3);
    }
#endif
    StoreBhtdChunk(kKernelGm_, qHalf, b, kHeadIdx, tokenStart, kNumHead_, kHeadDim_, alignK_);
    SyncEvent<HardEvent::MTE3_MTE2>(HardEvent::MTE3_MTE2);
#endif
  }
  __aicore__ inline void BuildCumulativeG(uint32_t b, uint32_t vHeadIdx, uint32_t tokenStart, LocalTensor<float> gLocal,
                                          LocalTensor<float> expGLocal, LocalTensor<float> gRaw,
                                          LocalTensor<float> loadScratch, uint32_t loadScratchElems) {
    LoadHeadScalarChunk(gGm_, gRaw, loadScratch, loadScratchElems, b, tokenStart, vHeadIdx, vNumHead_);
    // Inclusive prefix sum as a 6-round vector scan (was a 64-step scalar RMW
    // loop — one of the serial scalar hotspots behind the 0.73 issue ratio).
    Adds(gLocal, gRaw, 0.0f, FIXED_CHUNK_SIZE);
    PipeBarrier<PIPE_V>();
    for (uint32_t sh = 1; sh < FIXED_CHUNK_SIZE; sh <<= 1) {
      Add(gLocal[sh], gLocal[sh], gLocal, FIXED_CHUNK_SIZE - sh);
      PipeBarrier<PIPE_V>();
    }
    Exp(expGLocal, gLocal, FIXED_CHUNK_SIZE);
    PipeBarrier<PIPE_V>();
    const uint64_t dstOffset = BhtOffset(b, vHeadIdx, tokenStart, vNumHead_);
    DataCopyParams dstCopyParams{1, BytesToBlocks(FIXED_CHUNK_SIZE * sizeof(float)), 0, 0};
    // The V barrier does not order the prefix-sum output against its MTE3 store.
    SyncEvent<HardEvent::V_MTE3>(HardEvent::V_MTE3);
    DataCopy(gKernelGm_[dstOffset], gLocal, dstCopyParams);
  }

  // In-place: gramLocal = A = −strictlower(G ⊙ Λ) with Λ_ij = exp(a_i − a_j) for j < i.
  // Never forms γ_i/γ_j (overflow-safe: a_i − a_j ≤ 0 on the strict lower triangle).
  // Whole-block: Gather row-broadcasts a_i (masking folded into the offsets), one Sub with
  // src1RepStride=0 subtracts a_j without materialising a second 64x64, then Exp and one Mul.
  // gramLocal must already be negated by the caller. No value passes through the scalar unit.
  __aicore__ inline void ApplyLambdaNegStrictLower(LocalTensor<float> gramLocal, const LocalTensor<float> aLocal,
                                                  LocalTensor<float> mat) {
    Gather(mat, aLocal, lamOffBuf_.Get<uint32_t>(), 0U, ATTEN_ELEMS);
    PipeBarrier<PIPE_V>();
    // mat[i][j] -= a_j : src1 repeat stride 0 replays the 64-float a vector on every row.
    const BinaryRepeatParams rp{1, 1, 1, 8, 8, 0};
    Sub(mat, mat, aLocal, FIXED_CHUNK_SIZE, FIXED_CHUNK_SIZE, rp);
    PipeBarrier<PIPE_V>();
    Exp(mat, mat, ATTEN_ELEMS);
    PipeBarrier<PIPE_V>();
    Mul(gramLocal, gramLocal, mat, ATTEN_ELEMS);
    PipeBarrier<PIPE_V>();
  }

  // Row-scale: dst[i, :] *= scalePerRow[i]. Pure vector path — Brcb expands each
  // scale into one 32B block, then Mul replays that block across the row
  // (src1BlkStride=0) and advances one block per row (src1RepStride=1).
  // brcbScratch must hold rowsCount * FLOAT_PER_BLOCK floats.
  template <bool useBeta = false>
  __aicore__ inline void BroadcastMulRowsFloat(LocalTensor<float> dst, const LocalTensor<float> rows,
                                               const LocalTensor<float> scalePerRow, LocalTensor<float> brcbScratch,
                                               uint32_t rowsCount, uint32_t cols, uint32_t dstLda,
                                               uint32_t srcLda) {
    if constexpr (useBeta && REUSE_BETA_BROADCAST) {
      brcbScratch = storeBuf_.Get<float>();
    } else {
      const uint32_t blockCount = (rowsCount + FLOAT_PER_BLOCK - 1) / FLOAT_PER_BLOCK;
      Brcb(brcbScratch, scalePerRow, blockCount, {1, static_cast<uint16_t>(FLOAT_PER_BLOCK)});
      PipeBarrier<PIPE_V>();
    }

    const BinaryRepeatParams rp{1, 1, 0, static_cast<uint8_t>(dstLda / FLOAT_PER_BLOCK),
                                static_cast<uint8_t>(srcLda / FLOAT_PER_BLOCK), 1};
    uint32_t col = 0;
    for (; col + FLOAT_VEC_LEN <= cols; col += FLOAT_VEC_LEN) {
      Mul(dst[col], rows[col], brcbScratch, FLOAT_VEC_LEN, rowsCount, rp);
    }
    if (col < cols) {
      Mul(dst[col], rows[col], brcbScratch, cols - col, rowsCount, rp);
    }
    PipeBarrier<PIPE_V>();
  }
  __aicore__ inline void CastFloatRowsToHalfStrided(LocalTensor<half> dst, const LocalTensor<float> src,
                                                    uint32_t rows, uint32_t cols, uint32_t srcLda,
                                                    uint32_t dstLda) const {
    Cast(dst, src, RoundMode::CAST_NONE, static_cast<uint64_t>(cols), static_cast<uint8_t>(rows),
         {1, 1, static_cast<uint8_t>(dstLda * sizeof(half) / BLOCK_BYTES),
          static_cast<uint8_t>(srcLda * sizeof(float) / BLOCK_BYTES)});
    PipeBarrier<PIPE_V>();
  }

  // Replace half(src) with half(src + (scale - 1) * (src - half(src))).
  // Together with the original high-half product this packs both cross terms
  // into one second Cube call:
  //   XY ~= (1 - 1/s) X_hi*Y_hi + (X_hi+s*X_lo)(Y_hi+s*Y_lo)/s.
  __aicore__ inline void ReplaceHighWithMixed(LocalTensor<half> highInMixedOut,
                                              const LocalTensor<float> src,
                                              LocalTensor<float> floatScratch,
                                              uint32_t rows, uint32_t cols,
                                              uint32_t srcLda,
                                              uint32_t dstLda) const {
    Cast(floatScratch, highInMixedOut, RoundMode::CAST_NONE,
         static_cast<uint64_t>(cols), static_cast<uint8_t>(rows),
         {1, 1, static_cast<uint8_t>(dstLda * sizeof(float) / BLOCK_BYTES),
          static_cast<uint8_t>(dstLda * sizeof(half) / BLOCK_BYTES)});
    PipeBarrier<PIPE_V>();
    const BinaryRepeatParams params{
        1, 1, 1, static_cast<uint8_t>(dstLda * sizeof(float) / BLOCK_BYTES),
        static_cast<uint8_t>(srcLda * sizeof(float) / BLOCK_BYTES),
        static_cast<uint8_t>(dstLda * sizeof(float) / BLOCK_BYTES)};
    Sub(floatScratch, src, floatScratch, static_cast<uint64_t>(cols),
        static_cast<uint8_t>(rows), params);
    PipeBarrier<PIPE_V>();
    Muls(floatScratch, floatScratch, SPLIT_MIX_SCALE - 1.0f,
         static_cast<uint64_t>(cols), static_cast<uint8_t>(rows),
         {1, 1, static_cast<uint8_t>(dstLda * sizeof(float) / BLOCK_BYTES),
          static_cast<uint8_t>(dstLda * sizeof(float) / BLOCK_BYTES)});
    PipeBarrier<PIPE_V>();
    Add(floatScratch, src, floatScratch, static_cast<uint64_t>(cols),
        static_cast<uint8_t>(rows), params);
    PipeBarrier<PIPE_V>();
    Cast(highInMixedOut, floatScratch, RoundMode::CAST_NONE,
         static_cast<uint64_t>(cols), static_cast<uint8_t>(rows),
         {1, 1, static_cast<uint8_t>(dstLda * sizeof(half) / BLOCK_BYTES),
          static_cast<uint8_t>(dstLda * sizeof(float) / BLOCK_BYTES)});
    PipeBarrier<PIPE_V>();
  }

  __aicore__ inline void BuildHalfSplit(LocalTensor<half> high, LocalTensor<half> low,
                                        const LocalTensor<float> src,
                                        LocalTensor<float> floatScratch, uint32_t rows,
                                        uint32_t cols, uint32_t srcLda,
                                        uint32_t dstLda) const {
    CastFloatRowsToHalfStrided(high, src, rows, cols, srcLda, dstLda);
    Cast(floatScratch, high, RoundMode::CAST_NONE, static_cast<uint64_t>(cols),
         static_cast<uint8_t>(rows),
         {1, 1, static_cast<uint8_t>(dstLda * sizeof(float) / BLOCK_BYTES),
          static_cast<uint8_t>(dstLda * sizeof(half) / BLOCK_BYTES)});
    PipeBarrier<PIPE_V>();
    const BinaryRepeatParams subtractParams{
        1, 1, 1, static_cast<uint8_t>(dstLda * sizeof(float) / BLOCK_BYTES),
        static_cast<uint8_t>(srcLda * sizeof(float) / BLOCK_BYTES),
        static_cast<uint8_t>(dstLda * sizeof(float) / BLOCK_BYTES)};
    Sub(floatScratch, src, floatScratch, static_cast<uint64_t>(cols),
        static_cast<uint8_t>(rows), subtractParams);
    PipeBarrier<PIPE_V>();
    Cast(low, floatScratch, RoundMode::CAST_NONE, static_cast<uint64_t>(cols),
         static_cast<uint8_t>(rows),
         {1, 1, static_cast<uint8_t>(dstLda * sizeof(half) / BLOCK_BYTES),
          static_cast<uint8_t>(dstLda * sizeof(float) / BLOCK_BYTES)});
    PipeBarrier<PIPE_V>();
  }

  __aicore__ inline void AddCubeRows(LocalTensor<float> dst,
                                     const LocalTensor<float> cubeResult,
                                     uint32_t rows, uint32_t cols,
                                     uint32_t dstLda, uint32_t srcLda) const {
    const BinaryRepeatParams addParams{
        1, 1, 1, static_cast<uint8_t>(dstLda * sizeof(float) / BLOCK_BYTES),
        static_cast<uint8_t>(dstLda * sizeof(float) / BLOCK_BYTES),
        static_cast<uint8_t>(srcLda * sizeof(float) / BLOCK_BYTES)};
    Add(dst, dst, cubeResult, static_cast<uint64_t>(cols),
        static_cast<uint8_t>(rows), addParams);
    PipeBarrier<PIPE_V>();
  }

  // R = T @ R using three compensated Cube products. The low*low term is
  // intentionally omitted: the independent fp64 recurrence matrix showed it
  // is below the fp16 output boundary while these three terms restore parity.
  __aicore__ inline void ApplyTCompensated(LocalTensor<float> r,
                                           LocalTensor<half> tHigh,
                                           LocalTensor<half> tLow,
                                           LocalTensor<half> bHigh,
                                           LocalTensor<half> bLow,
                                           LocalTensor<float> cubeScratch,
                                           uint32_t nDim, uint32_t rLda) {
    for (uint32_t n0 = 0; n0 < nDim; n0 += FIXED_CHUNK_SIZE) {
      const uint32_t nCur = (nDim - n0) < FIXED_CHUNK_SIZE ? (nDim - n0) : FIXED_CHUNK_SIZE;
      BuildHalfSplit(bHigh, bLow, r[n0], cubeScratch, FIXED_CHUNK_SIZE, nCur, rLda, nCur);

      cubeGemm_.GemmApplyRaw(cubeScratch, tHigh, bHigh, nCur);
      Adds(r[n0], cubeScratch, 0.0f, static_cast<uint64_t>(nCur), FIXED_CHUNK_SIZE,
           {1, 1, static_cast<uint8_t>(rLda * sizeof(float) / BLOCK_BYTES),
            static_cast<uint8_t>(nCur * sizeof(float) / BLOCK_BYTES)});
      PipeBarrier<PIPE_V>();

      cubeGemm_.GemmApplyRaw(cubeScratch, tHigh, bLow, nCur);
      AddCubeRows(r[n0], cubeScratch, FIXED_CHUNK_SIZE, nCur, rLda, nCur);

      cubeGemm_.GemmApplyRaw(cubeScratch, tLow, bHigh, nCur);
      AddCubeRows(r[n0], cubeScratch, FIXED_CHUNK_SIZE, nCur, rLda, nCur);
    }
  }

  __aicore__ inline bool NeedsFp32ForwardSubstitution(const LocalTensor<float> a,
                                                      LocalTensor<float> absScratch,
                                                      LocalTensor<float> rowSums,
                                                      LocalTensor<float> reduceScratch) {
    // A is strict-lower, so full-row sums equal the |lower-triangle| sums.
    // Fold columns in 6 strided vector Adds (was 64 serialized ReduceSums),
    // then two whole-tensor reductions; exactly TWO scalars cross to S.
    Abs(absScratch, a, ATTEN_ELEMS);
    PipeBarrier<PIPE_V>();
    const uint32_t rowBlk = FIXED_CHUNK_SIZE * sizeof(float) / BLOCK_BYTES;
    for (uint32_t w = FIXED_CHUNK_SIZE / 2; w >= FLOAT_PER_BLOCK; w >>= 1) {
      const BinaryRepeatParams rp{1, 1, 1, static_cast<uint8_t>(rowBlk), static_cast<uint8_t>(rowBlk),
                                  static_cast<uint8_t>(rowBlk)};
      Add(absScratch, absScratch, absScratch[w], static_cast<uint64_t>(w), FIXED_CHUNK_SIZE, rp);
      PipeBarrier<PIPE_V>();
    }
    // Rows now hold their sum spread over the first 8 lanes; ReduceSum of that
    // 8-lane block per row == row sum. Gather the per-row 8-lane partials into
    // rowSums via one strided Add tree is done; finish with global max + sum.
    // Max of (partial-lane values) >= threshold/8 is NOT exact — instead reduce
    // each row's 8 lanes with one more strided fold to lane 0:
    for (uint32_t w = FLOAT_PER_BLOCK / 2; w >= 1; w >>= 1) {
      const BinaryRepeatParams rp{1, 1, 1, static_cast<uint8_t>(rowBlk), static_cast<uint8_t>(rowBlk),
                                  static_cast<uint8_t>(rowBlk)};
      Add(absScratch, absScratch, absScratch[w], static_cast<uint64_t>(w), FIXED_CHUNK_SIZE, rp);
      PipeBarrier<PIPE_V>();
    }
    // Lane 0 of each row now holds the full |row| sum; pack the 64 strided
    // lane-0 values with one Gather (offset table built once per launch).
    Gather(rowSums, absScratch, lane0OffBuf_.Get<uint32_t>(), 0U, FIXED_CHUNK_SIZE);
    PipeBarrier<PIPE_V>();
    ReduceMax(reduceScratch, rowSums, reduceScratch[8], FIXED_CHUNK_SIZE, /*calIndex=*/false);
    PipeBarrier<PIPE_V>();
    ReduceSum(reduceScratch[1], rowSums, reduceScratch[32], FIXED_CHUNK_SIZE);
    SyncEvent<HardEvent::V_S>(HardEvent::V_S);
    const float maxSum = reduceScratch.GetValue(0);
    const float totSum = reduceScratch.GetValue(1);
    return (totSum != totSum) || (maxSum >= FP32_FS_ROW_SUM_THRESHOLD);
  }

  // Materialise T = (I-A)^-1 with fixed-row forward-substitution blocks.
  // Each off-diagonal prefix update is one zero-padded, static 64^3 Cube call;
  // only the small diagonal blocks use scalar-issued fp32 Axpy operations.
  __aicore__ inline void BuildTBlocked(const LocalTensor<float> a, LocalTensor<float> tOut,
                                       LocalTensor<half> aHalf, LocalTensor<half> tHalf,
                                       LocalTensor<float> cScratch) {
    Duplicate(tOut, 0.0f, ATTEN_ELEMS);
    PipeBarrier<PIPE_V>();
    SyncEvent<HardEvent::V_S>(HardEvent::V_S);
    for (uint32_t i = 0; i < FIXED_CHUNK_SIZE; ++i) {
      tOut.SetValue(i * FIXED_CHUNK_SIZE + i, 1.0f);
    }
    SyncEvent<HardEvent::S_V>(HardEvent::S_V);

    // The packed operands grow monotonically with b0: every previously written
    // element is overwritten by the next Cast, while all padding stays zero.
    // Clear them once instead of clearing two full 64x64 buffers per block.
    Duplicate(aHalf, static_cast<half>(0), ATTEN_ELEMS);
    Duplicate(tHalf, static_cast<half>(0), ATTEN_ELEMS);
    PipeBarrier<PIPE_V>();

    for (uint32_t b0 = 0; b0 < FIXED_CHUNK_SIZE; b0 += T_SOLVE_BLOCK) {
      if (b0 > 0) {
        // First accumulate the conventional high*high product. Scale it by
        // (1-1/s), then use one mixed-half product to recover both cross terms.
        CastFloatRowsToHalfStrided(aHalf, a[b0 * FIXED_CHUNK_SIZE], T_SOLVE_BLOCK, b0,
                                   FIXED_CHUNK_SIZE, FIXED_CHUNK_SIZE);
        CastFloatRowsToHalfStrided(tHalf, tOut, b0, FIXED_CHUNK_SIZE,
                                   FIXED_CHUNK_SIZE, FIXED_CHUNK_SIZE);
        cubeGemm_.GemmBlockedTUpdate(cScratch, aHalf, tHalf);
        Muls(cScratch, cScratch, 1.0f - 1.0f / SPLIT_MIX_SCALE, ATTEN_ELEMS);
        PipeBarrier<PIPE_V>();
        AddCubeRows(tOut[b0 * FIXED_CHUNK_SIZE], cScratch, T_SOLVE_BLOCK,
                    FIXED_CHUNK_SIZE, FIXED_CHUNK_SIZE, FIXED_CHUNK_SIZE);

        ReplaceHighWithMixed(aHalf, a[b0 * FIXED_CHUNK_SIZE], cScratch,
                             T_SOLVE_BLOCK, b0, FIXED_CHUNK_SIZE,
                             FIXED_CHUNK_SIZE);
        ReplaceHighWithMixed(tHalf, tOut, cScratch, b0, FIXED_CHUNK_SIZE,
                             FIXED_CHUNK_SIZE, FIXED_CHUNK_SIZE);
        cubeGemm_.GemmBlockedTUpdate(cScratch, aHalf, tHalf);
        Muls(cScratch, cScratch, 1.0f / SPLIT_MIX_SCALE, ATTEN_ELEMS);
        PipeBarrier<PIPE_V>();
        AddCubeRows(tOut[b0 * FIXED_CHUNK_SIZE], cScratch, T_SOLVE_BLOCK,
                    FIXED_CHUNK_SIZE, FIXED_CHUNK_SIZE, FIXED_CHUNK_SIZE);
        SyncEvent<HardEvent::V_S>(HardEvent::V_S);
      }
      for (uint32_t row = b0 + 1; row < b0 + T_SOLVE_BLOCK; ++row) {
        const uint32_t aRowOffset = row * FIXED_CHUNK_SIZE;
        const uint32_t tRowOffset = row * FIXED_CHUNK_SIZE;
        for (uint32_t col = b0; col < row; ++col) {
          const float coefficient = a.GetValue(aRowOffset + col);
          Axpy(tOut[tRowOffset], tOut[col * FIXED_CHUNK_SIZE], coefficient,
               static_cast<int32_t>(FIXED_CHUNK_SIZE));
        }
      }
      SyncEvent<HardEvent::V_S>(HardEvent::V_S);
    }
    // Leave a compensated T split resident for the W and U applications:
    // tHalf is high(T), aHalf is low(T).
    BuildHalfSplit(tHalf, aHalf, tOut, cScratch, FIXED_CHUNK_SIZE,
                   FIXED_CHUNK_SIZE, FIXED_CHUNK_SIZE, FIXED_CHUNK_SIZE);
  }

  // Stable fp32 solve R = (I-A)^-1 R, with columns visited in increasing
  // order. Once row col is solved, all later rows can consume it in parallel.
  // Each destination still accumulates col=0..row-1 in the original order;
  // only independent destination rows share a vector instruction.
  // The source row is outside the destination range in every repeat.
  __aicore__ inline void Fp32ForwardSubstitution(const LocalTensor<float> a, LocalTensor<float> r, uint32_t dim,
                                                 uint32_t lda, LocalTensor<float> coefficients,
                                                 LocalTensor<float> broadcastScratch) {
    const BinaryRepeatParams params{1, 1, 0,
        static_cast<uint8_t>(lda / FLOAT_PER_BLOCK), 0, 1};
    for (uint32_t col = 0; col + 1 < FIXED_CHUNK_SIZE; ++col) {
      Gather(coefficients, a, lane0OffBuf_.Get<uint32_t>(),
             col * static_cast<uint32_t>(sizeof(float)), FIXED_CHUNK_SIZE);
      PipeBarrier<PIPE_V>();
      Brcb(broadcastScratch, coefficients, FIXED_CHUNK_SIZE / FLOAT_PER_BLOCK,
           {1, static_cast<uint16_t>(FLOAT_PER_BLOCK)});
      PipeBarrier<PIPE_V>();
      const uint8_t rows = static_cast<uint8_t>(FIXED_CHUNK_SIZE - col - 1);
      for (uint32_t offset = 0; offset < dim; offset += FLOAT_VEC_LEN) {
        MulAddDst(r[(col + 1) * lda + offset], r[col * lda + offset],
                  broadcastScratch[(col + 1) * FLOAT_PER_BLOCK],
                  static_cast<uint64_t>(FLOAT_VEC_LEN), rows, params);
      }
      // All updates finish before the next newly solved row is consumed,
      // and before the coefficient/broadcast buffers are reused.
      PipeBarrier<PIPE_V>();
    }
  }

#ifdef REPLAYSSM_WY_PAIRED
  __aicore__ inline void SolvePair(
      const LocalTensor<float> matrix, LocalTensor<float> w, LocalTensor<float> u,
      LocalTensor<float> coefficients, LocalTensor<float> broadcast, uint32_t solveRows, uint32_t firstCol = 0) {
    const uint32_t wLda = alignK_ + REPLAYSSM_WY_RHS_PAD_FLOATS;
    const uint32_t uLda = alignV_ + REPLAYSSM_WY_RHS_PAD_FLOATS;
    const BinaryRepeatParams wParams{1, 1, 0, static_cast<uint8_t>(wLda / FLOAT_PER_BLOCK), 0, 1};
    const BinaryRepeatParams uParams{1, 1, 0, static_cast<uint8_t>(uLda / FLOAT_PER_BLOCK), 0, 1};
    for (uint32_t col = firstCol; col + 1 < solveRows; ++col) {
      const uint32_t colInBatch = col % SOLVE_COLUMN_BATCH;
#ifdef REPLAYSSM_WY_SOLVE_SUFFIX
      const uint32_t group = col - colInBatch;
      const uint32_t gatheredRows = FIXED_CHUNK_SIZE - group;
      const uint32_t firstRowInGroup = group;
#else
      constexpr uint32_t gatheredRows = FIXED_CHUNK_SIZE;
      constexpr uint32_t firstRowInGroup = 0;
#endif
      if (colInBatch == 0) {
        const uint32_t coeffCount = SOLVE_COLUMN_BATCH * gatheredRows;
#ifdef REPLAYSSM_WY_SOLVE_SUFFIX
        // Sum the sizes of the preceding column groups.
        const uint32_t gatherOffset = col * (FIXED_CHUNK_SIZE + gatheredRows + SOLVE_COLUMN_BATCH) / 2;
#else
        constexpr uint32_t gatherOffset = 0;
#endif
        Gather(coefficients, matrix, lane0OffBuf_.Get<uint32_t>()[gatherOffset],
               col * static_cast<uint32_t>(sizeof(float)), coeffCount);
        PipeBarrier<PIPE_V>();
        Brcb(broadcast, coefficients, coeffCount / FLOAT_PER_BLOCK,
             {1, static_cast<uint16_t>(FLOAT_PER_BLOCK)});
        PipeBarrier<PIPE_V>();
      }
      auto scales = broadcast[(colInBatch * gatheredRows + col + 1 - firstRowInGroup) * FLOAT_PER_BLOCK];
      const uint8_t rows = static_cast<uint8_t>(solveRows - col - 1);
      for (uint32_t offset = 0; offset < kHeadDim_; offset += FLOAT_VEC_LEN) {
        MulAddDst(w[(col + 1) * wLda + offset], w[col * wLda + offset],
                  scales, static_cast<uint64_t>(FLOAT_VEC_LEN), rows, wParams);
      }
      for (uint32_t offset = 0; offset < vHeadDim_; offset += FLOAT_VEC_LEN) {
        MulAddDst(u[(col + 1) * uLda + offset], u[col * uLda + offset],
                  scales, static_cast<uint64_t>(FLOAT_VEC_LEN), rows, uParams);
      }
      // Column col + 1 consumes the result of column col in each RHS.
      PipeBarrier<PIPE_V>();
    }
  }
#ifdef REPLAYSSM_WY_BLOCKED_SOLVE
  static constexpr uint32_t SOLVE_SPLIT = FIXED_CHUNK_SIZE / 2;
  static_assert(SOLVE_SPLIT % SOLVE_COLUMN_BATCH == 0);
  static_assert(WyBlockCube::TILE == FIXED_CHUNK_SIZE);

  __aicore__ inline void UpdateBlockTail(LocalTensor<float> rhs, uint32_t dim, uint32_t lda,
                                         LocalTensor<half> packedRhs, LocalTensor<float> scratch) {
    constexpr uint32_t halfTile = SOLVE_SPLIT * FIXED_CHUNK_SIZE;
    constexpr uint32_t c0 = WyBlockCube::C0;
    constexpr uint32_t halfStrip = SOLVE_SPLIT * c0;
    const BinaryRepeatParams outputStride{
        1, 1, 1, static_cast<uint8_t>(lda / FLOAT_PER_BLOCK),
        static_cast<uint8_t>(lda / FLOAT_PER_BLOCK), c0 / FLOAT_PER_BLOCK};
    for (uint32_t offset = 0; offset < dim; offset += FIXED_CHUNK_SIZE) {
      BuildHalfSplit(packedRhs, packedRhs[halfTile], rhs[offset], scratch,
                     SOLVE_SPLIT, FIXED_CHUNK_SIZE, lda, FIXED_CHUNK_SIZE);
      auto result = blockCube_.Multiply(packedRhs);
      for (uint32_t n = 0; n < WyBlockCube::BLOCKS; ++n) {
        auto strip = result[n * WyBlockCube::STRIP];
        Add(strip, strip, strip[halfStrip], halfStrip);
      }
      PipeBarrier<PIPE_V>();
      for (uint32_t n = 0; n < WyBlockCube::BLOCKS; ++n) {
        auto dst = rhs[SOLVE_SPLIT * lda + offset + n * c0];
        Add(dst, dst, result[n * WyBlockCube::STRIP], static_cast<uint64_t>(c0),
            static_cast<uint8_t>(SOLVE_SPLIT), outputStride);
      }
      PipeBarrier<PIPE_V>();
      blockCube_.Free(result);
    }
  }

  __aicore__ inline void SolvePairBlocked(const LocalTensor<float> matrix, LocalTensor<float> w,
                                          LocalTensor<float> u, LocalTensor<half> packedRhs,
                                          LocalTensor<float> coefficients, LocalTensor<float> scratch) {
    SolvePair(matrix, w, u, coefficients, scratch, SOLVE_SPLIT);
    auto packedA = storeBuf_.Get<half>();
    const auto lowerLeft = matrix[SOLVE_SPLIT * FIXED_CHUNK_SIZE];
    // [A_hi A_hi; A_lo 0] @ [R_hi; R_lo] gives two 32-row contributions.
    // Sum them in FP32 before adding the off-diagonal update to the RHS.
    Duplicate(packedA, static_cast<half>(0), ATTEN_ELEMS);
    PipeBarrier<PIPE_V>();
    BuildHalfSplit(packedA, packedA[SOLVE_SPLIT * FIXED_CHUNK_SIZE], lowerLeft, scratch,
                   SOLVE_SPLIT, SOLVE_SPLIT, FIXED_CHUNK_SIZE, FIXED_CHUNK_SIZE);
    CastFloatRowsToHalfStrided(packedA[SOLVE_SPLIT], lowerLeft, SOLVE_SPLIT, SOLVE_SPLIT,
                               FIXED_CHUNK_SIZE, FIXED_CHUNK_SIZE);
    blockCube_.LoadLeft(packedA);
    UpdateBlockTail(w, kHeadDim_, alignK_, packedRhs, scratch);
    UpdateBlockTail(u, vHeadDim_, alignV_, packedRhs, scratch);
    SolvePair(matrix, w, u, coefficients, scratch, FIXED_CHUNK_SIZE, SOLVE_SPLIT);
  }
#endif
#endif

  template <bool reuseGram>
  __aicore__ inline void ProcessOneTask(uint32_t b, uint32_t kHeadIdx, uint32_t vHeadIdx, uint32_t chunkIdx,
                                      bool firstValueHead) {
    const uint32_t tokenStart = chunkIdx * FIXED_CHUNK_SIZE;
    if (tokenStart + FIXED_CHUNK_SIZE > seqlen_ || kHeadIdx >= kNumHead_ || vHeadIdx >= vNumHead_) {
      return;
    }
#ifdef REPLAYSSM_WY_RAW_INPUT
    if (rawInput_) {
      const auto rawChunks = rawChunksBuf_.Get<uint32_t>();
      currentInputStart_ = rawChunks.GetValue(2 * chunkIdx);
      currentReadRows_ = rawChunks.GetValue(2 * chunkIdx + 1);
    }
#endif
    LocalTensor<half> halfLocal = halfBuf_.Get<half>();
    LocalTensor<half> qHalf = qHalfBuf_.Get<half>();
    LocalTensor<float> rhs = rhsBuf_.Get<float>();
    LocalTensor<float> gLocal = gBuf_.Get<float>();
    LocalTensor<float> expGLocal = expGBuf_.Get<float>();
    LocalTensor<float> betaLocal = rowBuf_.Get<float>();
    LocalTensor<float> reduceScratch = negABuf_.Get<float>();
    LocalTensor<float> attnLocal = attnBuf_.Get<float>();
    LocalTensor<float> scratch = tmpBuf_.Get<float>();
    LocalTensor<half> betaScratch = reuseGram ? halfLocal : qHalf;
    const uint32_t wLda = alignK_ + REPLAYSSM_WY_RHS_PAD_FLOATS;
    const uint32_t uLda = alignV_ + REPLAYSSM_WY_RHS_PAD_FLOATS;

    // ---- Stage 1: K → halfLocal (half, full width) + Kβ → rhs, one 64-wide
    // slice at a time so the fp32 staging (scratch) stays 64x64. ----
    SyncEvent<HardEvent::MTE3_MTE2>(HardEvent::MTE3_MTE2);
    LoadBetaChunk(betaLocal, betaScratch, FIXED_CHUNK_SIZE * maxAlign_, b, tokenStart, vHeadIdx);
    if constexpr (REUSE_BETA_BROADCAST) {
      // The previous task drains its stores before returning. This task
      // reuses storeBuf_ for beta until the paired W/U stores after the solve.
      Brcb(storeBuf_.Get<float>(), betaLocal, FIXED_CHUNK_SIZE / FLOAT_PER_BLOCK,
           {1, static_cast<uint16_t>(FLOAT_PER_BLOCK)});
      PipeBarrier<PIPE_V>();
    }
#ifdef REPLAYSSM_WY_LOAD_K_ONCE
    // The beta gather can still be reading halfLocal when Gram is shared.
    SyncEvent<HardEvent::V_MTE2>(HardEvent::V_MTE2);
    LoadKChunk(b, kHeadIdx, tokenStart, halfLocal);
#endif
    for (uint32_t k0 = 0; k0 < kHeadDim_; k0 += FIXED_CHUNK_SIZE) {
      const uint32_t kCur = (kHeadDim_ - k0) < FIXED_CHUNK_SIZE ? (kHeadDim_ - k0) : FIXED_CHUNK_SIZE;
#ifndef REPLAYSSM_WY_LOAD_K_ONCE
      // MTE2 write below races prior V work on halfLocal/scratch without this.
      SyncEvent<HardEvent::V_MTE2>(HardEvent::V_MTE2);
      LoadBthdChunkSlice(kGm_, halfLocal, b, tokenStart, kHeadIdx, kNumHead_, kHeadDim_, alignK_, k0, kCur);
      SyncEvent<HardEvent::MTE2_V>(HardEvent::MTE2_V);
#endif
      // One strided Cast (dst rows lda=64 fp32, src rows lda=alignK half):
      // replaces 64 scalar-issued per-row Casts — the biggest scalar-issue sink.
      Cast(scratch, halfLocal[k0], RoundMode::CAST_NONE, static_cast<uint64_t>(kCur), FIXED_CHUNK_SIZE,
           {1, 1, static_cast<uint8_t>(FIXED_CHUNK_SIZE * sizeof(float) / BLOCK_BYTES),
            static_cast<uint8_t>(alignK_ * sizeof(half) / BLOCK_BYTES)});
      PipeBarrier<PIPE_V>();
      // attnLocal doubles as the Brcb workspace (needs 64*8 floats) while free.
      BroadcastMulRowsFloat<true>(rhs[k0], scratch, betaLocal, attnLocal, FIXED_CHUNK_SIZE, kCur, wLda,
                                  FIXED_CHUNK_SIZE);
    }
    // reduceScratch holds gRaw; attnLocal is the g-load scratch
    // (Hv<=64 ⇒ FIXED_CHUNK*Hv <= ATTEN_ELEMS). attnLocal was just V-written
    // (Brcb workspace) and is DataCopy'd (MTE2) inside — sync or it corrupts
    // both the g gather source and the in-flight Kβ product.
    SyncEvent<HardEvent::V_MTE2>(HardEvent::V_MTE2);
    BuildCumulativeG(b, vHeadIdx, tokenStart, gLocal, expGLocal, reduceScratch, attnLocal, ATTEN_ELEMS);

#ifdef REPLAYSSM_WY_EARLY_K_STORE
    if (firstValueHead) {
      // Both K slices are still resident. The first Gram iteration below drains
      // MTE3 before halfLocal can be overwritten by the V load.
      SyncEvent<HardEvent::MTE2_MTE3>(HardEvent::MTE2_MTE3);
      StoreBhtdChunk(kKernelGm_, halfLocal, b, kHeadIdx, tokenStart, kNumHead_, kHeadDim_, alignK_);
    }
#endif

    // Cube first forms K @ K^T from the original fp16 K values. Applying beta
    // afterwards in fp32 avoids the old extra rounding of fp16(beta*K) in the
    // Gram operand while preserving the same mathematical row scaling.
    LocalTensor<float> gram = attnLocal;
    if constexpr (reuseGram) {
      // qHalfBuf holds at least 8192 halves. Keep the 4096-float Gram here
      // until all value heads in this group finish. The row scale writes
      // directly to attnLocal, which is private to the current value head.
      gram = qHalf.template ReinterpretCast<float>();
      if (firstValueHead) {
        cubeGemm_.GemmGram(gram, halfLocal, scratch, kHeadDim_, alignK_);
      }
    } else {
      cubeGemm_.GemmGram(gram, halfLocal, scratch, kHeadDim_, alignK_);
    }
#ifdef REPLAYSSM_WY_STOP_GRAM
    PipeBarrier<PIPE_ALL>();
    return;
#endif
    BroadcastMulRowsFloat<true>(attnLocal, gram, betaLocal, scratch,
                                FIXED_CHUNK_SIZE, FIXED_CHUNK_SIZE,
                                FIXED_CHUNK_SIZE, FIXED_CHUNK_SIZE);
    SyncEvent<HardEvent::MTE2_V>(HardEvent::MTE2_V);
    Muls(attnLocal, attnLocal, -1.0f, ATTEN_ELEMS);
    PipeBarrier<PIPE_V>();
    ApplyLambdaNegStrictLower(attnLocal, gLocal, scratch);

    // Pass-1 RHS: rhs already holds βK; apply γ = exp(a) in place → W RHS.
    BroadcastMulRowsFloat(rhs, rhs, expGLocal, scratch, FIXED_CHUNK_SIZE, kHeadDim_, wLda, wLda);
#ifdef REPLAYSSM_WY_PAIRED
    auto u = pairedRhsBuf_.Get<float>();
    SyncEvent<HardEvent::V_MTE2>(HardEvent::V_MTE2);
    LoadBthdChunk(vGm_, halfLocal, b, tokenStart, vHeadIdx, vNumHead_, vHeadDim_, alignV_);
    SyncEvent<HardEvent::MTE2_V>(HardEvent::MTE2_V);
#if REPLAYSSM_WY_RHS_PAD_FLOATS > 0
    for (uint32_t c = 0; c < alignV_; c += FLOAT_VEC_LEN) {
      Cast(u[c], halfLocal[c], RoundMode::CAST_NONE, static_cast<uint64_t>(FLOAT_VEC_LEN), FIXED_CHUNK_SIZE,
           {1, 1, static_cast<uint8_t>(uLda / FLOAT_PER_BLOCK), static_cast<uint8_t>(alignV_ / HALF_PER_BLOCK)});
    }
#else
    Cast(u, halfLocal, RoundMode::CAST_NONE, chunkVElems_);
#endif
    PipeBarrier<PIPE_V>();
    BroadcastMulRowsFloat<true>(u, u, betaLocal, scratch, FIXED_CHUNK_SIZE, vHeadDim_, uLda, uLda);
#ifdef REPLAYSSM_WY_STOP_RHS
    PipeBarrier<PIPE_ALL>();
    return;
#endif
    uint32_t solveRows = FIXED_CHUNK_SIZE;
#ifdef REPLAYSSM_WY_TRIM_PADDED_SOLVE
    // Padding has k/v/beta zero, so its W/U right-hand sides and incoming
    // coefficients are zero. Prefix rows only depend on earlier prefix rows.
    if (trimPaddedSolve_) {
      solveRows = chunkRowsBuf_.Get<uint32_t>().GetValue(b * numChunks_ + chunkIdx);
    }
#endif
#ifdef REPLAYSSM_WY_BATCH_SOLVE_COLUMNS
    auto coeff = halfLocal.template ReinterpretCast<float>();
#else
    auto coeff = expGLocal;
#endif
#ifdef REPLAYSSM_WY_BLOCKED_SOLVE
    if (solveRows == FIXED_CHUNK_SIZE) {
      SolvePairBlocked(attnLocal, rhs, u, halfLocal, coeff, scratch);
    } else
#endif
    {
      SolvePair(attnLocal, rhs, u, coeff, scratch, solveRows);
    }
#ifdef REPLAYSSM_WY_STOP_SOLVE
    PipeBarrier<PIPE_ALL>();
    return;
#endif

    auto store = storeBuf_.Get<half>();
#if REPLAYSSM_WY_RHS_PAD_FLOATS > 0
    for (uint32_t c = 0; c < alignK_; c += FLOAT_VEC_LEN) {
      CastFloatRowsToHalfStrided(store[c], rhs[c], FIXED_CHUNK_SIZE, FLOAT_VEC_LEN, wLda, alignK_);
    }
#else
    Cast(store, rhs, RoundMode::CAST_NONE, chunkKElems_);
#endif
    SyncEvent<HardEvent::V_MTE3>(HardEvent::V_MTE3);
    StoreBhtdChunk(wKernelGm_, store, b, vHeadIdx, tokenStart, vNumHead_, kHeadDim_, alignK_);
#ifdef REPLAYSSM_WY_OVERLAP_OUTPUT_CAST
    // SolvePair has finished using halfLocal for V or column coefficients.
    // Keeping U here lets V cast U while MTE3 reads W from store.
    auto uStore = halfLocal;
#else
    SyncEvent<HardEvent::MTE3_V>(HardEvent::MTE3_V);
    auto uStore = store;
#endif
#if REPLAYSSM_WY_RHS_PAD_FLOATS > 0
    for (uint32_t c = 0; c < alignV_; c += FLOAT_VEC_LEN) {
      CastFloatRowsToHalfStrided(uStore[c], u[c], FIXED_CHUNK_SIZE, FLOAT_VEC_LEN, uLda, alignV_);
    }
#else
    Cast(uStore, u, RoundMode::CAST_NONE, chunkVElems_);
#endif
    SyncEvent<HardEvent::V_MTE3>(HardEvent::V_MTE3);
    StoreBhtdChunk(uKernelGm_, uStore, b, vHeadIdx, tokenStart, vNumHead_, vHeadDim_, alignV_);
#else
    // expGLocal is dead after γ was applied and can hold the 64 row sums;
    // betaLocal must survive for the pass-2 βV product.
    const bool useFp32ForwardSubstitution =
        NeedsFp32ForwardSubstitution(attnLocal, scratch, expGLocal, reduceScratch);
    // ---- Build T = (I−A)⁻¹ once (skipped on the fp32 fallback path, which
    // consumes A directly). tmpBuf holds T fp32; halfLocal (K half, dead after
    // the gram) is the reinterpreted C scratch; qHalf hosts both half stagings.
    LocalTensor<float> cScratch = halfLocal.template ReinterpretCast<float>();
    if (!useFp32ForwardSubstitution) {
      BuildTBlocked(attnLocal, scratch, qHalf, qHalf[ATTEN_ELEMS], cScratch);
    }
    // STAGECUT_3_gate_buildT

    // ---- W = T @ (γβK), resident in rhs. halfLocal stages R halves. ----
    if (useFp32ForwardSubstitution) {
      Fp32ForwardSubstitution(attnLocal, rhs, kHeadDim_, alignK_, expGLocal, scratch);
    } else {
      ApplyTCompensated(rhs, qHalf[ATTEN_ELEMS], qHalf, halfLocal,
                        halfLocal[ATTEN_ELEMS], scratch, kHeadDim_, alignK_);
    }
    // Kick the V load immediately (halfLocal is free once the W solve consumed
    // its stagings); the W store drains from storeBuf under the whole U phase.
    LocalTensor<half> storeLocal = storeBuf_.Get<half>();
    LoadBthdChunk(vGm_, halfLocal, b, tokenStart, vHeadIdx, vNumHead_, vHeadDim_, alignV_);
    Cast(storeLocal, rhs, RoundMode::CAST_NONE, chunkKElems_);
    SyncEvent<HardEvent::V_MTE3>(HardEvent::V_MTE3);
    StoreBhtdChunk(wKernelGm_, storeLocal, b, vHeadIdx, tokenStart, vNumHead_, kHeadDim_, alignK_);

    // ---- U = T @ (βV). ----
    SyncEvent<HardEvent::MTE2_V>(HardEvent::MTE2_V);
    Cast(rhs, halfLocal, RoundMode::CAST_NONE, chunkVElems_);
    PipeBarrier<PIPE_V>();
    BroadcastMulRowsFloat(rhs, rhs, betaLocal, scratch, FIXED_CHUNK_SIZE,
                          vHeadDim_, alignV_, alignV_);
    if (useFp32ForwardSubstitution) {
      Fp32ForwardSubstitution(attnLocal, rhs, vHeadDim_, alignV_, expGLocal, scratch);
      // storeBuf may still be feeding the W store (MTE3 reads) — order the U cast.
      SyncEvent<HardEvent::MTE3_V>(HardEvent::MTE3_V);
      Cast(storeLocal, rhs, RoundMode::CAST_NONE, chunkVElems_);
      SyncEvent<HardEvent::V_MTE3>(HardEvent::V_MTE3);
      StoreBhtdChunk(uKernelGm_, storeLocal, b, vHeadIdx, tokenStart, vNumHead_, vHeadDim_, alignV_);
    } else {
      ApplyTCompensated(rhs, qHalf[ATTEN_ELEMS], qHalf, halfLocal,
                        halfLocal[ATTEN_ELEMS], scratch, vHeadDim_, alignV_);
      SyncEvent<HardEvent::MTE3_V>(HardEvent::MTE3_V);
      Cast(storeLocal, rhs, RoundMode::CAST_NONE, chunkVElems_);
      SyncEvent<HardEvent::V_MTE3>(HardEvent::V_MTE3);
      StoreBhtdChunk(uKernelGm_, storeLocal, b, vHeadIdx, tokenStart, vNumHead_, vHeadDim_, alignV_);
    }
#endif
    SyncEvent<HardEvent::MTE3_MTE2>(HardEvent::MTE3_MTE2);

    if (firstValueHead) {
      StoreQKKernel(b, kHeadIdx, tokenStart, reuseGram ? halfLocal : qHalf);
    }
    PipeBarrier<PIPE_ALL>();
  }

  TPipe* pipe_{nullptr};
  bool valid_{false};
#ifdef REPLAYSSM_WY_BLOCKED_SOLVE
  WyBlockCube blockCube_;
#endif
#ifdef REPLAYSSM_WY_PAIRED
  TBuf<TPosition::VECCALC> pairedRhsBuf_;
#endif
  uint32_t batch_{0}, seqlen_{0}, kNumHead_{0}, vNumHead_{0}, kHeadDim_{0}, vHeadDim_{0};
  uint32_t chunkSize_{0}, numChunks_{0}, headGroups_{0}, alignK_{0}, alignV_{0}, chunkKElems_{0}, chunkVElems_{0};
  uint32_t maxAlign_{0};
#ifdef REPLAYSSM_WY_RAW_INPUT
  bool rawInput_{false};
  uint32_t currentInputStart_{0}, currentReadRows_{FIXED_CHUNK_SIZE};
  TBuf<TPosition::VECCALC> rawChunksBuf_;
#endif
#ifdef REPLAYSSM_WY_TRIM_PADDED_SOLVE
  bool trimPaddedSolve_{false};
  TBuf<TPosition::VECCALC> chunkRowsBuf_;
#endif
  uint32_t localWorkspaceSize_{0}, perCoreWorkspaceBytes_{0}, usedCoreNum_{1};
  GlobalTensor<half> qGm_, kGm_, vGm_, betaGm_, qKernelGm_, kKernelGm_, wKernelGm_, uKernelGm_;
  GlobalTensor<float> gGm_, gKernelGm_;
  WyCubeGemm cubeGemm_;
  TBuf<TPosition::VECCALC> halfBuf_, qHalfBuf_, rhsBuf_, attnBuf_, gBuf_,
      expGBuf_, tmpBuf_, rowBuf_, negABuf_, lamOffBuf_, gOffBuf_, betaOffBuf_, lane0OffBuf_, betaHalfBuf_, storeBuf_, mmLocalWsBuf_;
};

}  // namespace ChunkGatedDeltaRuleComputeWy

#endif
