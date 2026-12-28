// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

#include "ops.h"
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <acl/acl.h>
#include "aclrtlaunch_replayssm_sd_310p_compact.h"
#include "aclrtlaunch_replayssm_sd_310p_compact_batch.h"
#include "aclrtlaunch_replayssm_sd_310p_compact_cube.h"

#include <algorithm>

namespace replayssm_sd_310p {
void compact(const at::Tensor& checkpoint, const at::Tensor& d_cache,
                          const at::Tensor& k_cache, const at::Tensor& g_cache,
                          const at::Tensor& slots, const at::Tensor& positions,
                          const at::Tensor& bases, const at::Tensor& flush,
                          const at::Tensor& status, int64_t tile_v, int64_t cores,
                          c10::optional<at::Tensor> ring_slots, int64_t variant) {
  TORCH_CHECK(variant >= 1 && variant <= 4,
              "compact variant must be 1 (V12), 2 (batched FP32), 3 (fused FP32), or 4 (Cube)");
  const at::Tensor& ring_ids = ring_slots.has_value() ? *ring_slots : slots;
  TORCH_CHECK(checkpoint.device().type() == c10::DeviceType::PrivateUse1, "NPU tensors required");
  for (const auto& t : {d_cache, k_cache, g_cache, slots, positions, bases, flush, status}) {
    TORCH_CHECK(t.device() == checkpoint.device(), "All tensors must be on one NPU");
  }
  TORCH_CHECK(ring_ids.device() == checkpoint.device() &&
                  ring_ids.is_contiguous() &&
                  ring_ids.scalar_type() == at::kInt && ring_ids.dim() == 1 &&
                  ring_ids.numel() == slots.numel(),
              "ring_slots must be contiguous int32[B] on the same NPU");
  TORCH_CHECK(checkpoint.dim() == 4 && checkpoint.size(0) > 1 && checkpoint.size(2) == 128 &&
                  checkpoint.size(3) == 128 && checkpoint.scalar_type() == at::kHalf,
              "checkpoint must be FP16[slots,HV,128,128]");
  const int64_t num_slots = checkpoint.size(0);
  const int64_t value_heads = checkpoint.size(1);
  TORCH_CHECK(value_heads > 0 && value_heads <= 32,
              "compact supports 1..32 value heads");
  TORCH_CHECK(d_cache.dim() == 4, "d_cache must be a rank-4 ring tensor");
  const int64_t num_ring_slots = d_cache.size(0);
  TORCH_CHECK(num_ring_slots > 1 &&
                  d_cache.size(1) == value_heads && d_cache.size(3) == 128 &&
                  d_cache.scalar_type() == at::kHalf,
              "d_cache must be FP16[slots,HV,R,128]");
  const int64_t ring_len = d_cache.size(2);
  TORCH_CHECK(ring_len == 32, "R must be 32");
  TORCH_CHECK(k_cache.dim() == 4 && k_cache.size(0) == num_ring_slots &&
                  k_cache.size(2) == ring_len && k_cache.size(3) == 128 &&
                  k_cache.scalar_type() == at::kHalf,
              "k_cache must be FP16[slots,H,R,128]");
  const int64_t heads = k_cache.size(1);
  TORCH_CHECK(heads > 0 && value_heads > 0 && value_heads % heads == 0,
              "Invalid head geometry");
  TORCH_CHECK(variant == 1 || value_heads == 2 * heads,
              "batched compact requires exactly two value heads per key head");
  TORCH_CHECK(g_cache.sizes() == at::IntArrayRef({num_ring_slots, value_heads, ring_len}) &&
                  g_cache.scalar_type() == at::kFloat,
              "g_cache must be FP32[slots,HV,R]");
  TORCH_CHECK(checkpoint.stride(3) == 1 && checkpoint.stride(2) == 128 &&
                  checkpoint.stride(1) == 128 * 128 &&
                  checkpoint.stride(0) >= value_heads * 128 * 128,
              "checkpoint slot layout invalid");
  TORCH_CHECK(d_cache.stride(3) == 1 && d_cache.stride(2) == 128 &&
                  d_cache.stride(1) == ring_len * 128 &&
                  d_cache.stride(0) >= value_heads * ring_len * 128,
              "d_cache slot layout invalid");
  TORCH_CHECK(k_cache.stride(3) == 1 && k_cache.stride(2) == 128 &&
                  k_cache.stride(1) == ring_len * 128 &&
                  k_cache.stride(0) >= heads * ring_len * 128,
              "k_cache slot layout invalid");
  TORCH_CHECK(g_cache.stride(2) == 1 && g_cache.stride(1) == ring_len &&
                  g_cache.stride(0) >= value_heads * ring_len,
              "g_cache slot layout invalid");
  TORCH_CHECK(slots.dim() == 1 && slots.numel() > 0 && slots.numel() <= 1024,
              "slots must be [B], B=1..1024");
  const int64_t batch = slots.numel();
  for (const auto& t : {slots, positions, bases, flush}) {
    TORCH_CHECK(t.dim() == 1 && t.numel() == batch && t.scalar_type() == at::kInt &&
                    t.is_contiguous(), "slots/positions/bases/flush must be contiguous int32[B]");
  }
  TORCH_CHECK(tile_v == 32, "compact v1 requires tile_v=32");
  const int64_t tasks = batch * value_heads * (128 / tile_v);
  TORCH_CHECK(status.dim() == 1 && status.numel() == tasks && status.scalar_type() == at::kInt &&
                  status.is_contiguous(),
              "status must be contiguous int32[B*HV*(128/tile_v)]");
  TORCH_CHECK(cores >= 1 && cores <= 7, "cores must be in [1,7]");
  TORCH_CHECK((value_heads * (128 / tile_v)) % 8 == 0,
              "optimized compact requires a 32-byte aligned status row");
  TORCH_CHECK(value_heads * (128 / tile_v) * sizeof(int32_t) <=
                  tile_v * 128 * sizeof(at::Half),
              "optimized compact status row exceeds the output UB buffer");

  const c10_npu::OptionalNPUGuard guard(checkpoint.device());
  const auto stream = c10_npu::getCurrentNPUStream().stream();
  // Group neighboring value heads so all 8 status words in one 32-byte
  // block have a single core owner, including mixed flush batches.
  const int64_t heads_per_status_block = 8 / (128 / tile_v);
  const auto block_dim = static_cast<uint32_t>(std::min<int64_t>(
      cores, batch * value_heads / heads_per_status_block));
  if (variant >= 2) {
    constexpr int64_t dma_block_bytes = 32;
    for (const auto& t : {checkpoint, d_cache, k_cache, g_cache, status}) {
      TORCH_CHECK((t.storage_offset() * t.element_size()) % dma_block_bytes == 0 &&
                      (t.dim() == 1 || (t.stride(0) * t.element_size()) % dma_block_bytes == 0),
                  "batched compact requires 32-byte aligned data and slot strides");
    }
    const auto launch = variant == 4 ? aclrtlaunch_replayssm_sd_310p_compact_cube
                                     : aclrtlaunch_replayssm_sd_310p_compact_batch;
    const auto result = launch(
        block_dim, stream, checkpoint.data_ptr(), d_cache.data_ptr(), k_cache.data_ptr(), g_cache.data_ptr(),
        slots.data_ptr(), ring_ids.data_ptr(), positions.data_ptr(), bases.data_ptr(), flush.data_ptr(),
        status.data_ptr(), static_cast<uint32_t>(batch), static_cast<uint32_t>(num_slots),
        static_cast<uint32_t>(num_ring_slots), static_cast<uint32_t>(heads),
        static_cast<uint64_t>(checkpoint.stride(0)), static_cast<uint64_t>(d_cache.stride(0)),
        static_cast<uint64_t>(k_cache.stride(0)), static_cast<uint64_t>(g_cache.stride(0)),
        static_cast<uint32_t>(variant));
    TORCH_CHECK(result == ACL_SUCCESS, "Replay SD batched compact launch failed: ", result);
    return;
  }
  const auto result = aclrtlaunch_replayssm_sd_310p_compact(
      block_dim, stream, checkpoint.data_ptr(),
      d_cache.data_ptr(), k_cache.data_ptr(), g_cache.data_ptr(), slots.data_ptr(), ring_ids.data_ptr(),
      positions.data_ptr(), bases.data_ptr(), flush.data_ptr(), status.data_ptr(),
      static_cast<uint32_t>(batch), static_cast<uint32_t>(num_slots), static_cast<uint32_t>(num_ring_slots),
      static_cast<uint32_t>(heads), static_cast<uint32_t>(value_heads),
      static_cast<uint32_t>(ring_len), static_cast<uint64_t>(checkpoint.stride(0)),
      static_cast<uint64_t>(d_cache.stride(0)), static_cast<uint64_t>(k_cache.stride(0)),
      static_cast<uint64_t>(g_cache.stride(0)), static_cast<uint32_t>(tile_v),
      static_cast<uint32_t>(variant));
  TORCH_CHECK(result == ACL_SUCCESS, "Replay SD compact launch failed: ", result);
}
}  // namespace replayssm_sd_310p
