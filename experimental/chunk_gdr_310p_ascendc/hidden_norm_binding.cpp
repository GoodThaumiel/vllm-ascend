// SPDX-License-Identifier: Apache-2.0
#include <ATen/ops/empty.h>
#include <ATen/ops/empty_like.h>
#include <acl/acl.h>
#include <tiling/platform/platform_ascendc.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>

#include <algorithm>
#include <cmath>
#include <tuple>

#include "aclrtlaunch_prefill_310p_hidden_norm.h"
#include "aclrtlaunch_prefill_310p_hidden_norm_residual.h"
#include "hidden_norm_layout.h"

namespace {
std::tuple<at::Tensor, at::Tensor> launch(
    const at::Tensor& x, const at::Tensor& gamma, double epsilon, int64_t tile, bool fold, bool prefetch,
    const at::Tensor& residual, const at::Tensor& sum)
{
    using namespace hidden_norm;
    const float eps = static_cast<float>(epsilon);
    TORCH_CHECK(x.is_privateuseone() && x.dim() == 2 && x.size(1) == WIDTH &&
                    x.size(0) > 0 && x.size(0) <= (1 << 20) &&
                    x.is_contiguous() && x.scalar_type() == at::kHalf && x.storage_offset() % 16 == 0,
                "expected aligned contiguous NPU FP16 x [rows, 2048]");
    TORCH_CHECK(gamma.device() == x.device() && gamma.sizes() == at::IntArrayRef({WIDTH}) &&
                    gamma.is_contiguous() && gamma.scalar_type() == at::kHalf && gamma.storage_offset() % 16 == 0,
                "expected aligned contiguous FP16 gamma [2048] on x's device");
    TORCH_CHECK((tile == 8 || tile == 16) && std::isfinite(eps) && eps > 0,
                "expected tile 8 or 16 and positive finite epsilon");
    TORCH_CHECK(!prefetch || tile == 8, "hidden RMSNorm prefetch requires tile 8");
    const c10_npu::OptionalNPUGuard guard(x.device());
    auto* platform = platform_ascendc::PlatformAscendCManager::GetInstance();
    TORCH_CHECK(platform != nullptr && platform->GetCoreNumAiv() > 0, "could not query vector cores");
    uint64_t available = 0;
    platform->GetCoreMemSize(platform_ascendc::CoreMemType::UB, available);
    TORCH_CHECK(available >= UbBytes(tile, residual.defined(), prefetch), "insufficient UB for hidden RMSNorm tile");
    const uint32_t rows = x.size(0);
    const uint32_t cores = std::min<uint32_t>(platform->GetCoreNumAiv(), (rows + tile - 1) / tile);

    auto y = at::empty_like(x);
    auto inverse = at::empty({(rows + 7u) & ~7u, 1}, x.options().dtype(at::kFloat));
    const auto stream = c10_npu::getCurrentNPUStream().stream();
    const auto status = residual.defined()
        ? aclrtlaunch_prefill_310p_hidden_norm_residual(
            cores, stream, x.data_ptr(), gamma.data_ptr(), y.data_ptr(), inverse.data_ptr(),
            residual.data_ptr(), sum.data_ptr(), rows, eps, fold, prefetch)
        : aclrtlaunch_prefill_310p_hidden_norm(
            cores, stream, x.data_ptr(), gamma.data_ptr(), y.data_ptr(), inverse.data_ptr(), rows, eps, tile, fold, prefetch);
    TORCH_CHECK(status == ACL_SUCCESS, "310P hidden RMSNorm launch failed: ", status);
    return {y, inverse.narrow(0, 0, rows)};
}
std::tuple<at::Tensor, at::Tensor> forward(
    const at::Tensor& x, const at::Tensor& gamma, double epsilon, int64_t tile, bool fold, bool prefetch)
{
    return launch(x, gamma, epsilon, tile, fold, prefetch, {}, {});
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> with_residual(
    const at::Tensor& x, const at::Tensor& residual, const at::Tensor& gamma, double eps, bool fold, bool prefetch)
{
    TORCH_CHECK(residual.device() == x.device() && residual.scalar_type() == at::kHalf &&
                    residual.sizes() == x.sizes() && residual.is_contiguous() && residual.storage_offset() % 16 == 0,
                "expected aligned contiguous FP16 residual with x's shape and device");
    auto sum = at::empty_like(x);
    auto [y, inverse] = launch(x, gamma, eps, 8, fold, prefetch, residual, sum);
    return {y, inverse, sum};
}
} // namespace

TORCH_LIBRARY(prefill_310p_hidden_norm, m)
{
    m.def("forward(Tensor x, Tensor gamma, float eps, int tile, bool fold=False, bool prefetch=False) -> (Tensor, Tensor)");
    m.def("with_residual(Tensor x, Tensor residual, Tensor gamma, float eps, bool fold=False, bool prefetch=False) -> (Tensor, Tensor, Tensor)");
    m.def("forward_prefetch(Tensor x, Tensor gamma, float eps) -> (Tensor, Tensor)");
    m.def("with_residual_prefetch(Tensor x, Tensor residual, Tensor gamma, float eps) -> (Tensor, Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(prefill_310p_hidden_norm, PrivateUse1, m)
{
    m.impl("forward", &forward);
    m.impl("with_residual", &with_residual);
    m.impl("forward_prefetch", [](const at::Tensor& x, const at::Tensor& gamma, double eps) {
        return forward(x, gamma, eps, 8, true, true);
    });
    m.impl("with_residual_prefetch", [](const at::Tensor& x, const at::Tensor& residual, const at::Tensor& gamma,
                                      double eps) {
        return with_residual(x, residual, gamma, eps, true, true);
    });
}
