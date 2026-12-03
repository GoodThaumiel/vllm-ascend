// SPDX-License-Identifier: Apache-2.0
#include <ATen/ops/empty.h>
#include <acl/acl.h>
#include <tiling/platform/platform_ascendc.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>

#include <algorithm>
#include <optional>

#ifdef REPLAYSSM_CONV_INDEXED_INPUT
#include "aclrtlaunch_prefill_310p_conv_indexed.h"
#endif
#include "aclrtlaunch_prefill_310p_conv_tile32.h"
#ifdef REPLAYSSM_CONV_SPLIT_OUTPUT
#include "aclrtlaunch_prefill_310p_conv_split_qkv.h"
#endif

namespace {
at::Tensor run_impl(const at::Tensor& x, const at::Tensor& weight, at::Tensor state, const at::Tensor& offsets,
                    const at::Tensor& slots, const at::Tensor& hasState, const at::Tensor* sourceRows,
                    bool splitQkv = false)
{
    TORCH_CHECK(x.dim() == 2 && x.size(1) % 256 == 0 && x.size(1) <= 8192 && x.size(0) <= 16384,
                "310P prefill Conv expects [tokens, channels] with channels divisible by 256");
    TORCH_CHECK(x.size(0) > 0 && x.size(1) > 0, "310P prefill Conv requires nonempty input");
    const auto channels = x.size(1);
    TORCH_CHECK(!splitQkv || channels == 4096, "310P QKV Conv expects 1024/1024/2048 channels");
    const auto inputStride = x.is_contiguous() ? channels : x.stride(0);
    TORCH_CHECK(x.stride(1) == 1 && inputStride >= channels && inputStride <= 8192 && inputStride % 16 == 0,
                "310P prefill Conv requires unit channel stride and aligned input rows");
    const auto batch = slots.numel();
    TORCH_CHECK(batch > 0 && batch <= 128 && weight.sizes() == at::IntArrayRef({4, channels}),
                "310P prefill Conv expects width four and between 1 and 128 sequences");
    TORCH_CHECK(state.dim() == 3 && state.size(1) >= 3 && state.size(2) == channels,
                "310P prefill Conv expects [slots, history >= 3, channels]");
    TORCH_CHECK(slots.dim() == 1 && offsets.sizes() == at::IntArrayRef({batch + 1}) && hasState.sizes() == slots.sizes(),
                "310P prefill Conv expects packed offsets and per-sequence slots and state masks");
    for (const auto& tensor : {weight, state, offsets, slots, hasState}) {
        TORCH_CHECK(tensor.device() == x.device() && tensor.is_contiguous(),
                    "310P prefill Conv inputs must be contiguous and on the same device");
    }
    for (const auto& tensor : {x, weight, state}) {
        TORCH_CHECK(tensor.storage_offset() % 16 == 0, "310P prefill Conv requires aligned FP16 views");
    }
    TORCH_CHECK(x.scalar_type() == at::kHalf && weight.scalar_type() == at::kHalf &&
                    state.scalar_type() == at::kHalf && offsets.scalar_type() == at::kInt &&
                    slots.scalar_type() == at::kInt && hasState.scalar_type() == at::kInt,
                "310P prefill Conv expects FP16 data and INT32 metadata");
    auto tokens = x.size(0);
    if (sourceRows != nullptr) {
        TORCH_CHECK(sourceRows->dim() == 1 && sourceRows->numel() > 0 && sourceRows->numel() <= tokens &&
                        sourceRows->scalar_type() == at::kLong && sourceRows->is_contiguous() &&
                        sourceRows->device() == x.device(),
                    "310P indexed Conv expects contiguous INT64 source rows");
        tokens = sourceRows->numel();
    }
    const c10_npu::OptionalNPUGuard guard(x.device());
    auto* platform = platform_ascendc::PlatformAscendCManager::GetInstance();
    TORCH_CHECK(platform != nullptr && platform->GetCoreNumAiv() > 0, "could not query Vector cores");
    const auto cores = std::min<uint32_t>(platform->GetCoreNumAiv(), batch * (channels / 256));
    const auto stream = c10_npu::getCurrentNPUStream().stream();
    auto y = at::empty({tokens, channels}, x.options());
#ifdef REPLAYSSM_CONV_SPLIT_OUTPUT
    if (splitQkv) {
        void* rowData = sourceRows != nullptr ? sourceRows->data_ptr() : x.data_ptr();
        const auto status = aclrtlaunch_prefill_310p_conv_split_qkv(cores, stream, x.data_ptr(), weight.data_ptr(),
            state.data_ptr(), offsets.data_ptr(), slots.data_ptr(), hasState.data_ptr(), rowData, y.data_ptr(),
            inputStride, batch, state.size(1), tokens, x.size(0), state.size(0), sourceRows != nullptr);
        TORCH_CHECK(status == ACL_SUCCESS, "310P prefill QKV Conv launch failed: ", status);
        return y.view({-1});
    }
#endif
#ifdef REPLAYSSM_CONV_INDEXED_INPUT
    const auto status = sourceRows != nullptr ?
        aclrtlaunch_prefill_310p_conv_indexed(cores, stream, x.data_ptr(), weight.data_ptr(), state.data_ptr(),
            offsets.data_ptr(), slots.data_ptr(), hasState.data_ptr(), sourceRows->data_ptr(), y.data_ptr(),
            channels, inputStride, batch, state.size(1), tokens, x.size(0), state.size(0)) :
#else
    const auto status =
#endif
        aclrtlaunch_prefill_310p_conv_tile32(cores, stream, x.data_ptr(), weight.data_ptr(), state.data_ptr(),
            offsets.data_ptr(), slots.data_ptr(), hasState.data_ptr(), y.data_ptr(), channels, inputStride,
            batch, state.size(1), tokens, state.size(0));
    TORCH_CHECK(status == ACL_SUCCESS, "310P prefill Conv launch failed: ", status);
    return y;
}

at::Tensor run(const at::Tensor& x, const at::Tensor& weight, at::Tensor state, const at::Tensor& offsets,
               const at::Tensor& slots, const at::Tensor& hasState)
{
    return run_impl(x, weight, state, offsets, slots, hasState, nullptr);
}

#ifdef REPLAYSSM_CONV_INDEXED_INPUT
at::Tensor run_indexed(const at::Tensor& x, const at::Tensor& weight, at::Tensor state, const at::Tensor& offsets,
                       const at::Tensor& slots, const at::Tensor& hasState, const at::Tensor& sourceRows)
{
    return run_impl(x, weight, state, offsets, slots, hasState, &sourceRows);
}
#endif
#ifdef REPLAYSSM_CONV_SPLIT_OUTPUT
at::Tensor run_split_qkv(const at::Tensor& x, const at::Tensor& weight, at::Tensor state, const at::Tensor& offsets,
                        const at::Tensor& slots, const at::Tensor& hasState,
                        const std::optional<at::Tensor>& sourceRows)
{
    return run_impl(x, weight, state, offsets, slots, hasState, sourceRows ? &*sourceRows : nullptr, true);
}
#endif
}

TORCH_LIBRARY(prefill_310p_conv, m) {
#ifdef REPLAYSSM_CONV_SPLIT_OUTPUT
    m.def("conv_split_qkv(Tensor x, Tensor weight, Tensor(a!) state, Tensor offsets, Tensor slots,"
          " Tensor has_state, Tensor? source_rows=None) -> Tensor");
#endif
#ifdef REPLAYSSM_CONV_INDEXED_INPUT
    m.def("conv_indexed(Tensor x, Tensor weight, Tensor(a!) state, Tensor offsets, Tensor slots,"
          " Tensor has_state, Tensor source_rows) -> Tensor");
#endif
    m.def("conv_tile32(Tensor x, Tensor weight, Tensor(a!) state, Tensor offsets, Tensor slots, Tensor has_state) -> Tensor");
#ifdef REPLAYSSM_CONV_STRIDED_INPUT
    m.def("conv_strided(Tensor x, Tensor weight, Tensor(a!) state, Tensor offsets, Tensor slots, Tensor has_state) -> Tensor");
#endif
}
TORCH_LIBRARY_IMPL(prefill_310p_conv, PrivateUse1, m) {
#ifdef REPLAYSSM_CONV_SPLIT_OUTPUT
    m.impl("conv_split_qkv", &run_split_qkv);
#endif
#ifdef REPLAYSSM_CONV_INDEXED_INPUT
    m.impl("conv_indexed", &run_indexed);
#endif
    m.impl("conv_tile32", &run);
#ifdef REPLAYSSM_CONV_STRIDED_INPUT
    m.impl("conv_strided", &run);
#endif
}
