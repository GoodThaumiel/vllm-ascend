// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace ChunkGatedDeltaRuleComputeWy {

using namespace AscendC;

template <HardEvent event>
__aicore__ inline void SyncEvent(HardEvent evt);

// Full 64^3 tile on M200. Operands arrive as ND FP16 in UB, and the result
// stays in NZ FP32 in UB for the vector update of the second diagonal block.
class WyBlockCube {
 public:
  static constexpr uint32_t TILE = 64;
  static constexpr uint32_t C0 = 16;
  static constexpr uint32_t BLOCKS = TILE / C0;
  static constexpr uint32_t STRIP = TILE * C0;
  static constexpr uint32_t FRACTAL = C0 * C0;
  static constexpr uint32_t ELEMENTS = TILE * TILE;

  __aicore__ inline void Init(TPipe* pipe) {
    pipe->InitBuffer(aL1_, ELEMENTS * sizeof(half));
    pipe->InitBuffer(bL1_, ELEMENTS * sizeof(half));
    pipe->InitBuffer(aL0_, ELEMENTS * sizeof(half));
    pipe->InitBuffer(bL0_, ELEMENTS * sizeof(half));
    pipe->InitBuffer(cL0_, 1, ELEMENTS * sizeof(float));
    pipe->InitBuffer(cUb_, 1, ELEMENTS * sizeof(float));
  }

  __aicore__ inline void LoadLeft(const LocalTensor<half> a) {
    auto l1 = aL1_.Get<half>();
    auto l0 = aL0_.Get<half>();
    CopyNdToL1(l1, a);
    LoadData2DParams params{};
    params.repeatTimes = BLOCKS;
    params.srcStride = BLOCKS;
    for (uint32_t m = 0; m < BLOCKS; ++m) {
      LoadData(l0[m * STRIP], l1[m * FRACTAL], params);
    }
    SyncEvent<HardEvent::MTE1_M>(HardEvent::MTE1_M);
  }

  __aicore__ inline LocalTensor<float> Multiply(const LocalTensor<half> b) {
    auto l1 = bL1_.Get<half>();
    auto l0 = bL0_.Get<half>();
    CopyNdToL1(l1, b);
    LoadData2DParams params{};
    params.repeatTimes = BLOCKS;
    params.srcStride = BLOCKS;
    params.ifTranspose = true;
    for (uint32_t k = 0; k < BLOCKS; ++k) {
      // Convert B's [Nblock, Kblock, k, n] NZ to [Kblock, Nblock, n, k].
      LoadData(l0[k * STRIP], l1[k * FRACTAL], params);
    }
    SyncEvent<HardEvent::MTE1_M>(HardEvent::MTE1_M);

    auto acc = cL0_.AllocTensor<float>();
    MmadParams madd{};
    madd.m = TILE;
    madd.n = TILE;
    madd.k = TILE;
    madd.cmatrixInitVal = true;
    Mmad(acc, aL0_.Get<half>(), l0, madd);
    cL0_.EnQue(acc);
    acc = cL0_.DeQue<float>();
    auto result = cUb_.AllocTensor<float>();
    DataCopyEnhancedParams drain{};
    drain.blockMode = BlockMode::BLOCK_MODE_MATRIX;
    DataCopy(result, acc, DataCopyParams{BLOCKS, BLOCKS, 0, 0}, drain);
    cUb_.EnQue(result);
    cL0_.FreeTensor(acc);
    return cUb_.DeQue<float>();
  }

  __aicore__ inline void Free(LocalTensor<float> result) {
    cUb_.FreeTensor(result);
  }

 private:
  __aicore__ inline void CopyNdToL1(LocalTensor<half> l1, const LocalTensor<half> nd) {
    SyncEvent<HardEvent::V_MTE3>(HardEvent::V_MTE3);
    for (uint32_t col = 0; col < BLOCKS; ++col) {
      DataCopy(l1[col * STRIP], nd[col * C0], DataCopyParams{TILE, 1, BLOCKS - 1, 0});
    }
    SyncEvent<HardEvent::MTE3_MTE1>(HardEvent::MTE3_MTE1);
  }

  TBuf<TPosition::A1> aL1_;
  TBuf<TPosition::B1> bL1_;
  TBuf<TPosition::A2> aL0_;
  TBuf<TPosition::B2> bL0_;
  TQue<TPosition::CO1, 1> cL0_;
  TQue<TPosition::CO2, 1> cUb_;
};

}  // namespace ChunkGatedDeltaRuleComputeWy
