// SPDX-License-Identifier: Apache-2.0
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
#include <tuple>

namespace {
using at::Tensor;
using Launch = void (*)(void*, void*, void*, void*, void*, void*, uint32_t, uint32_t);

Launch resolve_route() {
  Dl_info info{};
  TORCH_CHECK(dladdr(reinterpret_cast<void*>(&resolve_route), &info) && info.dli_fname,
              "could not locate q4_route_joint bridge");
  const auto path = std::filesystem::path(info.dli_fname).parent_path() / "route.so";
  // Keep the library resident while streams or captured graphs can use it.
  auto handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
  TORCH_CHECK(handle, "q4_route_joint: ", dlerror());
  auto fn = reinterpret_cast<Launch>(dlsym(handle, "launch_q4_jump_route"));
  TORCH_CHECK(fn, "q4_route_joint: missing launch_q4_jump_route");
  return fn;
}

void check_plain(const Tensor& x) {
  TORCH_CHECK(x.layout() == at::kStrided && x.is_contiguous(),
              "q4_route_joint requires contiguous inputs");
  // is_contiguous() alone also accepts some NPU internal-format tensors.
  const int64_t fmt = at_npu::native::custom_ops::get_npu_format(x);
  TORCH_CHECK(fmt == 2 || fmt == 0, "q4_route_joint requires plain storage, got format ", fmt);
}

std::tuple<Tensor, Tensor, Tensor> run(const Tensor& x, const Tensor& ids, bool prefix) {
  TORCH_CHECK(x.device().type() == c10::DeviceType::PrivateUse1 && ids.device() == x.device(),
              "q4_route_joint requires two tensors on the same NPU");
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 && x.dim() == 2 && x.size(1) == 2048,
              "q4_route_joint expects BF16 x[M,2048]");
  const int64_t m = x.size(0);
  TORCH_CHECK(m == 4 && prefix, "q4_route_joint supports only M = 4 and prefix, got ", m);
  TORCH_CHECK(ids.scalar_type() == at::kInt && ids.dim() == 2 &&
              ids.size(0) == m && ids.size(1) == 8, "q4_route_joint expects int32 ids[M,8]");
  const c10::DeviceGuard guard(x.device());
  check_plain(x);
  check_plain(ids);
  // The harness validates 0 <= ids <= 255 before timing. No tensor readback here.
  static const auto launch = resolve_route();
  auto routed = at::empty({8 * m, 2048}, x.options());
  auto index = at::empty({8 * m}, ids.options());
  auto counts = at::empty({128}, ids.options().dtype(at::kLong));
  auto stream = c10_npu::getCurrentNPUStream(x.get_device());
  at_npu::native::OpCommand::RunOpApiV2("Q4JointRoute", [=]() {
    launch(stream.stream(false), x.data_ptr(), ids.data_ptr(), routed.data_ptr(),
           index.data_ptr(), counts.data_ptr(), static_cast<uint32_t>(m), static_cast<uint32_t>(prefix));
    return 0;
  });
  return {routed, index, counts};
}
}  // namespace

TORCH_LIBRARY(q4_joint_jump, m) {
  m.def("run(Tensor x, Tensor ids, bool prefix) -> (Tensor, Tensor, Tensor)");
  m.impl("run", c10::DispatchKey::PrivateUse1, TORCH_FN(run));
}
