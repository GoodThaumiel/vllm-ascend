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

#include "aclrtlaunch_prefill_310p_q_norm.h"

namespace {
void check_inputs(const at::Tensor& x, const at::Tensor& weight)
{
    constexpr int64_t width = 256;
    TORCH_CHECK(x.dim() == 2 && x.size(1) == width && x.size(0) > 0 && x.size(0) <= (1 << 20) &&
                    x.size(0) % 8 == 0 && x.is_contiguous() && x.scalar_type() == at::kHalf,
                "expected contiguous FP16 x [rows, 256] with rows divisible by 8");
    TORCH_CHECK(weight.sizes() == at::IntArrayRef({width}) && weight.is_contiguous() &&
                    weight.scalar_type() == at::kHalf && weight.device() == x.device(),
                "expected contiguous FP16 weight [256] on the same device");
    TORCH_CHECK(x.storage_offset() % 16 == 0 && weight.storage_offset() % 16 == 0,
                "expected 32-byte aligned tensor offsets");
}

at::Tensor launch(const at::Tensor& x, const at::Tensor& inverse, const at::Tensor& weight,
                  float eps, uint32_t computeInverse)
{
    const c10_npu::OptionalNPUGuard guard(x.device());
    auto* platform = platform_ascendc::PlatformAscendCManager::GetInstance();
    TORCH_CHECK(platform != nullptr && platform->GetCoreNumAiv() > 0, "could not query vector cores");
    const uint32_t cores = std::min<uint32_t>(platform->GetCoreNumAiv(), (x.size(0) + 63) / 64);
    auto out = at::empty_like(x);
    const auto stream = c10_npu::getCurrentNPUStream().stream();
    const auto status = aclrtlaunch_prefill_310p_q_norm(
        cores, stream, x.data_ptr(), inverse.data_ptr(), weight.data_ptr(), out.data_ptr(), x.size(0), eps, computeInverse);
    TORCH_CHECK(status == ACL_SUCCESS, "310P Q RMSNorm output launch failed: ", status);
    return out;
}

at::Tensor apply_inverse(const at::Tensor& x, const at::Tensor& inverse, const at::Tensor& weight)
{
    check_inputs(x, weight);
    TORCH_CHECK(inverse.numel() == x.size(0) && inverse.is_contiguous() && inverse.scalar_type() == at::kFloat &&
                    inverse.device() == x.device() && inverse.storage_offset() % 8 == 0,
                "expected one contiguous 32-byte aligned FP32 inverse RMS per row on the same device");
    return launch(x, inverse, weight, 0.0f, 0);
}

std::tuple<at::Tensor, at::Tensor> forward(const at::Tensor& x, const at::Tensor& weight, double eps, int64_t root)
{
    check_inputs(x, weight);
    TORCH_CHECK(root >= 1 && root <= 3,
                "expected refined rsqrt (1), vector sqrt and division (2), or stripe reduction (3)");
    TORCH_CHECK(std::isfinite(static_cast<float>(eps)) && static_cast<float>(eps) > 0,
                "epsilon must be finite and positive in FP32");
    auto inverse = at::empty({x.size(0), 1}, x.options().dtype(at::kFloat));
    return {launch(x, inverse, weight, eps, root), inverse};
}
} // namespace

TORCH_LIBRARY(prefill_310p_q_norm, m)
{
    m.def("apply_inverse(Tensor x, Tensor inverse, Tensor weight) -> Tensor");
    m.def("forward(Tensor x, Tensor weight, float eps, int root=1) -> (Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(prefill_310p_q_norm, PrivateUse1, m)
{
    m.impl("apply_inverse", &apply_inverse);
    m.impl("forward", &forward);
}
