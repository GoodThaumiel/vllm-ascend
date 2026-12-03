// SPDX-License-Identifier: Apache-2.0
#include <ATen/ops/empty.h>
#include <acl/acl.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>

#include "aclrtlaunch_replayssm_310p_prefill_gmm1.h"
#include "aclrtlaunch_replayssm_310p_prefill_gmm2.h"

namespace {
constexpr int64_t kExperts = 256;
constexpr uint32_t kCores = 8;

void check_tensor(const at::Tensor& tensor, const at::Tensor& input, at::ScalarType dtype)
{
    TORCH_CHECK(tensor.device() == input.device() && tensor.scalar_type() == dtype &&
                    tensor.is_contiguous() && tensor.storage_offset() == 0,
                "310P prefill GMM expects contiguous tensors with zero storage offset on one device");
}

at::Tensor output(const at::Tensor& x, const at::Tensor& weight, const at::Tensor& scale,
                  const at::Tensor& groups, bool prequant)
{
    const int64_t k = prequant ? 2048 : 256;
    const int64_t n = prequant ? 512 : 2048;
    TORCH_CHECK(x.dim() == 2 && x.size(1) == k && x.size(0) % 8 == 0 &&
                    x.size(0) >= 1024 && x.size(0) <= 65536,
                "310P prefill GMM expects 1024 to 65536 expanded rows in multiples of eight");
    check_tensor(x, x, prequant ? at::kChar : at::kHalf);
    check_tensor(weight, x, at::kChar);
    check_tensor(scale, x, at::kFloat);
    check_tensor(groups, x, at::kLong);
    TORCH_CHECK(weight.sizes() == at::IntArrayRef({kExperts, n, k}) &&
                    scale.sizes() == at::IntArrayRef({kExperts, n}) &&
                    groups.sizes() == at::IntArrayRef({kExperts}),
                "310P prefill GMM weight, scale or group list geometry does not match");
    return at::empty({x.size(0), n}, x.options().dtype(at::kHalf));
}

at::Tensor gmm1(const at::Tensor& x, const at::Tensor& weight, const at::Tensor& scale,
                const at::Tensor& groups, const at::Tensor& tokenScale)
{
    const c10_npu::OptionalNPUGuard guard(x.device());
    check_tensor(tokenScale, x, at::kFloat);
    TORCH_CHECK(tokenScale.sizes() == at::IntArrayRef({x.size(0)}),
                "310P prefill GMM1 needs one FP32 scale per sorted input row");
    auto y = output(x, weight, scale, groups, true);
    // NPUStream::stream() submits any queued torch_npu commands before
    // the direct ACL launch. The inputs and outputs stay on this stream.
    const auto stream = c10_npu::getCurrentNPUStream().stream();
    const auto result = aclrtlaunch_replayssm_310p_prefill_gmm1(
        kCores, stream, x.data_ptr(), weight.data_ptr(), scale.data_ptr(),
        groups.data_ptr(), tokenScale.data_ptr(), y.data_ptr(), static_cast<uint32_t>(x.size(0)));
    TORCH_CHECK(result == ACL_SUCCESS, "310P prefill GMM1 launch failed: ", result);
    return y;
}

at::Tensor gmm2(const at::Tensor& x, const at::Tensor& weight, const at::Tensor& scale,
                const at::Tensor& groups)
{
    const c10_npu::OptionalNPUGuard guard(x.device());
    auto y = output(x, weight, scale, groups, false);
    const auto stream = c10_npu::getCurrentNPUStream().stream();
    const auto result = aclrtlaunch_replayssm_310p_prefill_gmm2(
        kCores, stream, x.data_ptr(), weight.data_ptr(), scale.data_ptr(),
        groups.data_ptr(), y.data_ptr(), static_cast<uint32_t>(x.size(0)));
    TORCH_CHECK(result == ACL_SUCCESS, "310P prefill GMM2 launch failed: ", result);
    return y;
}
}

TORCH_LIBRARY(replayssm_310p_prefill_gmm, m) {
    m.def("gmm1(Tensor x, Tensor weight, Tensor scale, Tensor groups, Tensor token_scale) -> Tensor");
#ifdef GMM2_PROBE_OP
    m.def(GMM2_PROBE_OP "(Tensor x, Tensor weight, Tensor scale, Tensor groups) -> ()");
#else
    m.def("gmm2(Tensor x, Tensor weight, Tensor scale, Tensor groups) -> Tensor");
#endif
}
TORCH_LIBRARY_IMPL(replayssm_310p_prefill_gmm, PrivateUse1, m) {
    m.impl("gmm1", &gmm1);
#ifdef GMM2_PROBE_OP
    m.impl(GMM2_PROBE_OP, [](const at::Tensor& x, const at::Tensor& weight, const at::Tensor& scale,
                            const at::Tensor& groups) {
        (void)gmm2(x, weight, scale, groups);
    });
#else
    m.impl("gmm2", &gmm2);
#endif
}
