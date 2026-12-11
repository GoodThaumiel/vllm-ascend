// SPDX-License-Identifier: Apache-2.0
#include "kernel_operator.h"
#include "../layout.h"

using namespace AscendC;
using namespace dflash310;

namespace {
template <HardEvent Event>
__aicore__ inline void Sync() {
  SetFlag<Event>(EVENT_ID0);
  WaitFlag<Event>(EVENT_ID0);
}
}

extern "C" __global__ __aicore__ void dflash_310p_patch_draft_ids(
    GM_ADDR candidates, GM_ADDR tiles, GM_ADDR ids_out,
    uint32_t candidate_count, uint32_t tile_count, uint32_t id_count) {
  constexpr uint32_t kTileWords = 2 * kDmaLanes;
  GlobalTensor<int32_t> candidates_gm, tiles_gm, ids_gm;
  candidates_gm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(candidates), 2 * candidate_count);
  tiles_gm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(tiles), kTileWords * tile_count);
  ids_gm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(ids_out), id_count);

  TPipe pipe;
  TBuf<TPosition::VECCALC> tile_buffer, ids_buffer;
  pipe.InitBuffer(tile_buffer, kTileWords * sizeof(int32_t));
  pipe.InitBuffer(ids_buffer, kDmaLanes * sizeof(int32_t));
  auto tile = tile_buffer.Get<int32_t>();
  auto ids = ids_buffer.Get<int32_t>();
  // Each descriptor owns a distinct 32B output block. Other lanes in the
  // block can hold anchors or prompt tokens, so preserve them bitwise.
  for (uint32_t i = GetBlockIdx(); i < tile_count; i += GetBlockNum()) {
    DataCopy(tile, tiles_gm[i * kTileWords], kTileWords);
    Sync<HardEvent::MTE2_S>();
    const uint32_t offset = static_cast<uint32_t>(tile.GetValue(0));
    if (offset % kDmaLanes != 0 || offset > id_count - kDmaLanes) {
      continue;
    }
    DataCopy(ids, ids_gm[offset], kDmaLanes);
    Sync<HardEvent::MTE2_S>();
    for (uint32_t lane = 0; lane < kDmaLanes; ++lane) {
      const uint32_t source = static_cast<uint32_t>(tile.GetValue(1 + lane));
      if (source < candidate_count) {
        // The high word distinguishes valid vocabulary IDs from negative
        // sentinels and malformed IDs. The original tensor is still checked
        // by the runner's deferred validation.
        const int32_t token = candidates_gm.GetValue(2 * source);
        const int32_t high = candidates_gm.GetValue(2 * source + 1);
        ids.SetValue(lane, high == 0 && token >= 0 ? token : 0);
      }
    }
    Sync<HardEvent::S_MTE3>();
    DataCopy(ids_gm[offset], ids, kDmaLanes);
    Sync<HardEvent::MTE3_S>();
  }
}
