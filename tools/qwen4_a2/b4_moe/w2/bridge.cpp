// SPDX-License-Identifier: Apache-2.0
// 910C TP2-shape W2 only. The validated route supplies counts in [0,32] summing to
// M. Avoid device readback in a recorded graph. Nonzero offsets are valid
// for contiguous, 32-byte aligned x and count slices (data_ptr includes them).
#include <ATen/ATen.h>
#include <c10/core/DeviceGuard.h>
#include <torch/library.h>
#include <torch_npu/csrc/aten/NPUNativeFunctions.h>
#include <torch_npu/csrc/aten/CustomFunctions.h>
#include <torch_npu/csrc/core/npu/NPUFormat.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <cstdint>
#include <dlfcn.h>
#include <filesystem>

namespace {
using at::Tensor;
using Launch = void (*)(void*, void*, void*, void*, void*, uint32_t, uint32_t);

Launch resolve() {
    Dl_info info{};
    TORCH_CHECK(dladdr(reinterpret_cast<void*>(&resolve), &info) && info.dli_fname,
                "cannot locate q4_w2 bridge");
    const auto file = std::filesystem::path(info.dli_fname).parent_path() / "w2.so";
    // Retain the DSO until process exit, including all graph replays.
    auto handle = dlopen(file.c_str(), RTLD_NOW | RTLD_LOCAL);
    TORCH_CHECK(handle, "q4_w2: ", dlerror());
    auto fn = reinterpret_cast<Launch>(dlsym(handle, "launch_q4_w2"));
    TORCH_CHECK(fn, "q4_w2: missing launch_q4_w2");
    return fn;
}

void plain(const Tensor& t) {
    const auto f = at_npu::native::custom_ops::get_npu_format(t);
    TORCH_CHECK((f == 2 || f == 0) && t.layout() == at::kStrided &&
                t.is_contiguous() && (reinterpret_cast<uintptr_t>(t.data_ptr()) % 32 == 0),
                "q4_w2 needs aligned, plain, contiguous inputs and output");
}

Tensor run(const Tensor& x, const Tensor& w, const Tensor& count, int64_t variant) {
    TORCH_CHECK(x.device().type() == c10::DeviceType::PrivateUse1 &&
                w.device() == x.device() && count.device() == x.device(),
                "q4_w2 expects three tensors on the same NPU");
    TORCH_CHECK(variant == 7, "expected packed variant 7");
    TORCH_CHECK(x.scalar_type() == at::kBFloat16 && x.dim() == 2 &&
                (x.size(0) >= 32 && x.size(0) <= 256 && x.size(0) % 32 == 0) && x.size(1) == 256,
                "expected x[32:256:32,256] BF16");
    TORCH_CHECK(count.scalar_type() == at::kLong && count.dim() == 1 &&
                count.size(0) == 256, "expected dense int64 count[256]");
    const c10::DeviceGuard guard(x.device());
    plain(x);
    plain(count);
    TORCH_CHECK(w.scalar_type() == at::kBFloat16 && w.dim() == 3 &&
                w.size(0) == 256 && w.size(1) == 256 && w.size(2) == 2048 &&
                w.stride(0) == 524288 &&
                (variant >= 6 ? (w.stride(1) == 1 && w.stride(2) == 256 &&
                                  at_npu::native::custom_ops::get_npu_format(w) == 29) :
                                 (w.stride(1) == 2048 && w.stride(2) == 1 && w.is_contiguous() &&
                                  at_npu::native::custom_ops::get_npu_format(w) == 2)) &&
                w.storage_offset() == 0 && w.layout() == at::kStrided &&
                reinterpret_cast<uintptr_t>(w.data_ptr()) % 32 == 0,
                "expected BF16 ND [256,256,2048] or variant 6/7 NZ view");
    const uint32_t rows = static_cast<uint32_t>(x.size(0));
    static const auto launch = resolve();
    auto y = at::empty({x.size(0), 2048}, x.options());
    plain(y);
    auto stream = c10_npu::getCurrentNPUStream(x.get_device());
    at_npu::native::OpCommand::RunOpApiV2("Q4W2", [=]() {
        launch(stream.stream(false), x.data_ptr(), w.data_ptr(), count.data_ptr(), y.data_ptr(),
               rows, static_cast<uint32_t>(variant));
        return 0;
    });
    return y;
}
} // namespace

TORCH_LIBRARY(q4_down_four, m) {
    m.def("run(Tensor x, Tensor w, Tensor count, int variant) -> Tensor");
    m.impl("run", c10::DispatchKey::PrivateUse1, TORCH_FN(run));
}
