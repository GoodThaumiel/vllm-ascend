// SPDX-License-Identifier: Apache-2.0
#include "kernel_operator.h"

using namespace AscendC;

extern "C" __global__ __aicore__ void dflash_310p_mask_copy(GM_ADDR src, GM_ADDR dst, uint32_t blocks) {
  constexpr uint32_t kLanes = 16;
  constexpr uint32_t kTileBlocks = 1024;
  const uint32_t per_core = (blocks + GetBlockNum() - 1) / GetBlockNum();
  const uint32_t start = GetBlockIdx() * per_core;
  if (start >= blocks) {
    return;
  }
  const uint32_t end = start + per_core < blocks ? start + per_core : blocks;
  GlobalTensor<half> input;
  GlobalTensor<half> output;
  input.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(src), blocks * kLanes);
  output.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(dst), blocks * kLanes);
  TPipe pipe;
  TBuf<TPosition::VECCALC> buffer;
  pipe.InitBuffer(buffer, kTileBlocks * kLanes * sizeof(half));
  LocalTensor<half> local = buffer.Get<half>();
  for (uint32_t offset = start; offset < end; offset += kTileBlocks) {
    const uint32_t count = (end - offset < kTileBlocks ? end - offset : kTileBlocks) * kLanes;
    DataCopy(local, input[offset * kLanes], count);
    SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
    DataCopy(output[offset * kLanes], local, count);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
  }
}
