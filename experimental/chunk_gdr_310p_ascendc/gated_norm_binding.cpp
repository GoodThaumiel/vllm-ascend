// SPDX-License-Identifier: Apache-2.0
#include <ATen/ops/empty_like.h>
#include <ATen/ops/empty.h>
#include <acl/acl.h>
#include <tiling/platform/platform_ascendc.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>

#include <algorithm>
#include <cmath>
#include <tuple>

#include "aclrtlaunch_prefill_310p_gated_norm.h"

namespace {
std::tuple<at::Tensor, at::Tensor> run(const at::Tensor& x, const at::Tensor& gate, const at::Tensor& weight,
                                      double eps, int64_t mode)
{
    constexpr int64_t width = 128;
    TORCH_CHECK(x.dim() == 2 && x.size(1) == width && x.size(0) > 0 && x.size(0) <= (1 << 20) && x.is_contiguous(),
                "expected contiguous x with shape [rows, 128]");
    TORCH_CHECK(weight.sizes() == at::IntArrayRef({width}) && weight.is_contiguous(), "expected contiguous weight[128]");
    TORCH_CHECK(std::isfinite(static_cast<float>(eps)) && static_cast<float>(eps) > 0,
                "epsilon must be finite and positive in FP32");
    TORCH_CHECK(mode >= 0 && mode <= 5,
                "expected FP16 (0), stage dump (1), FP32 (2), refined rsqrt (3), "
                "pre-normalized (4), or folded reduction with sqrt/div (5)");
    TORCH_CHECK(gate.numel() == x.numel() && gate.size(-1) == width, "gate shape must match x");
    int64_t heads = 1;
    int64_t gateStride = width;
    if (!gate.is_contiguous()) {
        TORCH_CHECK(gate.dim() == 3 && gate.size(1) == 16 && gate.stride(2) == 1 && gate.stride(1) == width &&
                        gate.stride(0) >= 16 * width && gate.stride(0) % 16 == 0 && gate.stride(0) <= 8192,
                    "expected packed gate with shape [tokens, 16, 128]");
        heads = gate.size(1);
        gateStride = gate.stride(0);
    }
    for (const auto& input : {x, gate, weight}) {
        TORCH_CHECK(input.device() == x.device() && input.scalar_type() == at::kHalf && input.storage_offset() % 16 == 0,
                    "expected aligned FP16 inputs on the same device");
    }

    const c10_npu::OptionalNPUGuard guard(x.device());
    auto* platform = platform_ascendc::PlatformAscendCManager::GetInstance();
    TORCH_CHECK(platform != nullptr && platform->GetCoreNumAiv() > 0, "could not query vector cores");
    const uint32_t cores = std::min<uint32_t>(platform->GetCoreNumAiv(), (x.size(0) + 63) / 64);
    const auto stream = c10_npu::getCurrentNPUStream().stream();
    auto y = at::empty_like(x);
    auto stages = at::empty({mode == 1 ? 2 : 0, x.size(0), width}, x.options());
    auto status = aclrtlaunch_prefill_310p_gated_norm(cores, stream, x.data_ptr(), gate.data_ptr(), weight.data_ptr(),
                                                      y.data_ptr(), mode == 1 ? stages.data_ptr() : y.data_ptr(),
                                                      x.size(0), heads, gateStride, eps, mode);
    TORCH_CHECK(status == ACL_SUCCESS, "310P gated RMSNorm launch failed: ", status);
    return {y, stages};
}

at::Tensor run_folded(const at::Tensor& x, const at::Tensor& gate, const at::Tensor& weight, double eps)
{
    return std::get<0>(run(x, gate, weight, eps, 5));
}
} // namespace

TORCH_LIBRARY(prefill_310p_gated_norm, m) {
    m.def("forward(Tensor x, Tensor gate, Tensor weight, float eps, int mode=0) -> (Tensor, Tensor)");
    m.def("forward_folded(Tensor x, Tensor gate, Tensor weight, float eps) -> Tensor");
}
TORCH_LIBRARY_IMPL(prefill_310p_gated_norm, PrivateUse1, m) {
    m.impl("forward", &run);
    m.impl("forward_folded", &run_folded);
}
