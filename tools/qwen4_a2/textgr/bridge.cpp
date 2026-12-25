// SPDX-License-Identifier: Apache-2.0
#include <c10/core/DeviceGuard.h>
#include <torch/library.h>
#include <ATen/ATen.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <dlfcn.h>
#include <filesystem>
using at::Tensor;
using Launch = void (*)(void*, void*, void*, void*, void*, void*, void*, void*, void*, uint32_t, uint32_t, uint32_t);
static Launch resolve(const char* file) {
  Dl_info info{};
  TORCH_CHECK(dladdr(reinterpret_cast<void*>(&resolve), &info));
  auto path = std::filesystem::path(info.dli_fname).parent_path() / file;
  auto handle = dlopen(path.c_str(), RTLD_LOCAL | RTLD_NOW);
  TORCH_CHECK(handle, dlerror());
  auto fn = reinterpret_cast<Launch>(dlsym(handle, "run"));
  TORCH_CHECK(fn != nullptr);
  return fn;
}
static std::tuple<Tensor, Tensor> apply_tgr(const Tensor& x, const Tensor& d, const Tensor& u, const Tensor& w,
                                            const Tensor& g, int64_t step, int64_t cores) {
  TORCH_CHECK(cores > 0 && cores <= 20);
  const c10::DeviceGuard guard(x.device());
  static auto prefill = resolve("Pgv.so"), decode = resolve("Dnkv.so");
  int64_t m = x.size(0);
  bool small = m >= 1 && m <= 128;
  bool mid = false;
#if Q4_TEXTGR_MID
  mid = m >= 129 && m <= 1536 && cores == 20 && step == 256;
#endif
  TORCH_CHECK((small && step == 128) || mid || (m >= 1024 && m <= 16384 && step >= 56 && step <= 112 && step % 8 == 0));
  TORCH_CHECK(x.dim() == 2 && x.size(1) == 8192 && d.sizes() == at::IntArrayRef({256, 8192}) &&
              u.sizes() == at::IntArrayRef({8192, 256}) && w.sizes() == at::IntArrayRef({4, 8192}) &&
              g.numel() == 8192);
  for (auto t : {&x, &d, &u, &w, &g}) {
    TORCH_CHECK(t->device() == x.device() && t->is_contiguous() &&
                t->scalar_type() == (t == &g ? at::kFloat : at::kBFloat16));
  }
  auto y = at::empty({m, 2048}, x.options()), z = at::empty({m, 4}, x.options());
  auto bytes = (small || mid) ? (m * (8192 + 256) * 2 + 2 * step * 260 * 2)
                              : (cores * step * (3 * 8192 + 2 * 256 + 2 * 260) * 2);
  bytes += m * 8192 * 2;
  auto ws = at::empty({bytes + 4096}, x.options().dtype(at::kByte));
  auto fn = small ? decode : prefill;
#if Q4_TEXTGR_MID
  if (mid) {
    static auto medium = resolve("M64.so");
    fn = medium;
  }
#endif
  auto stream = c10_npu::getCurrentNPUStream(x.get_device());
  void *xx = x.data_ptr(), *dd = d.data_ptr(), *uu = u.data_ptr(), *ww = w.data_ptr(), *gg = g.data_ptr();
  void *yy = y.data_ptr(), *zz = z.data_ptr(), *buf = ws.data_ptr();
  at_npu::native::OpCommand::RunOpApiV2("Q4TextGR", [=]() {
    fn(stream.stream(false), xx, dd, uu, ww, gg, yy, zz, buf, m, step, cores);
    return 0;
  });
  return {y, z};
}
TORCH_LIBRARY(q4_loop, m) {
#if Q4_TEXTGR_MID
  m.def("max_mid_rows() -> int", []() -> int64_t { return 1536; });
  m.def("supports_mid() -> bool", []() { return true; });
#endif
  m.def("run(Tensor x, Tensor d, Tensor u, Tensor w, Tensor g, int step, int cores) -> (Tensor, Tensor)");
  m.impl("run", c10::DispatchKey::PrivateUse1, TORCH_FN(apply_tgr));
}
