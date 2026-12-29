// SPDX-License-Identifier: Apache-2.0
#include <ATen/ATen.h>
#include <c10/core/DeviceGuard.h>
#include <torch/library.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <dlfcn.h>
#include <filesystem>

namespace {
using at::Tensor;
using Launch = void (*)(void*, void**, uint32_t*);
Launch resolve() {
  Dl_info info{};
  TORCH_CHECK(dladdr(reinterpret_cast<void*>(&resolve), &info));
  auto path = std::filesystem::path(info.dli_fname).parent_path() / "pack.so";
  auto handle = dlopen(path.c_str(), RTLD_LOCAL | RTLD_NOW);
  TORCH_CHECK(handle, dlerror());
  auto fn = reinterpret_cast<Launch>(dlsym(handle, "run"));
  TORCH_CHECK(fn != nullptr);
  return fn;
}
void submit(std::initializer_list<const Tensor*> tensors,std::array<uint32_t,5> args) {
  std::array<void*,12> ptr{};
  int i=0;
  const auto device=(*tensors.begin())->device();
  for (auto* t:tensors){
    TORCH_CHECK(t->device()==device && t->device().type()==c10::DeviceType::PrivateUse1);
    TORCH_CHECK(t->is_contiguous() || (i==0 && (args[0]==1 || args[0]==2)));
    ptr[i++]=t->data_ptr();
  }
  const c10::DeviceGuard guard(device);
  static auto launch=resolve();
  auto stream=c10_npu::getCurrentNPUStream(device.index());
  at_npu::native::OpCommand::RunOpApiV2("Q4GateUnpack",[=]() mutable {
    launch(stream.stream(false),ptr.data(),args.data());
    return 0;
  });
}
void split(const Tensor& x,const Tensor& router,const Tensor& shared,const Tensor& gate,bool one){
  TORCH_CHECK(x.dim()==2 && x.scalar_type()==at::kFloat && x.size(0)>0 && x.size(0)<=4096);
  auto n=x.size(0),w=x.size(1)-256-(one?16:0);
  TORCH_CHECK(one && (w==128 || w==256 || w==512));
  TORCH_CHECK(router.sizes()==at::IntArrayRef({n,256}) && router.scalar_type()==at::kFloat);
  TORCH_CHECK(shared.sizes()==at::IntArrayRef({n,w}) && shared.scalar_type()==at::kBFloat16);
  TORCH_CHECK(gate.sizes()==at::IntArrayRef({n,1}) && gate.scalar_type()==at::kBFloat16);
  for(const auto* t:{&x,&router,&shared,&gate}){
    TORCH_CHECK(t->is_contiguous() && t->storage_offset()==0 && reinterpret_cast<uintptr_t>(t->data_ptr())%32==0);
  }
  TORCH_CHECK(!x.is_alias_of(router) && !x.is_alias_of(shared) && !x.is_alias_of(gate));
  TORCH_CHECK(!router.is_alias_of(shared) && !router.is_alias_of(gate) && !shared.is_alias_of(gate));
  submit({&x,&router,&shared,&gate},{uint32_t(n),uint32_t(w),uint32_t(one),0,0});
}
}
TORCH_LIBRARY(q4_gate_unpack,m){
  m.def("split(Tensor x, Tensor(a!) router, Tensor(b!) shared, Tensor(c!) gate, bool one) -> ()");
  m.impl("split",c10::DispatchKey::PrivateUse1,TORCH_FN(split));
}
