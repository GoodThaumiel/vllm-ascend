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
using P=uint8_t*;
using Launch=void(*)(void*,P,P,P,P,P,P,P,uint32_t,uint32_t,uint32_t);
Launch resolve(){
    Dl_info info{};
    TORCH_CHECK(dladdr(reinterpret_cast<void*>(&resolve),&info) && info.dli_fname);
    auto path=std::filesystem::path(info.dli_fname).parent_path()/"tail.so";
    auto handle=dlopen(path.c_str(),RTLD_NOW|RTLD_LOCAL);
    TORCH_CHECK(handle,dlerror());
    auto fn=reinterpret_cast<Launch>(dlsym(handle,"launch_tail"));
    TORCH_CHECK(fn);
    return fn;
}
std::tuple<Tensor,Tensor> run(const Tensor& y,const Tensor& inv,const Tensor& p,const Tensor& s,const Tensor& g,int64_t mode,int64_t tiles){
    TORCH_CHECK(s.device().type()==c10::DeviceType::PrivateUse1 && s.dim()==2 && s.size(1)==2048);
    const c10::DeviceGuard guard(s.device());
    const int64_t m=s.size(0);
    TORCH_CHECK(4<=m && m<=32 && m%4==0 && mode==2);
    TORCH_CHECK((tiles==1 || tiles==2 || tiles==4 || tiles==8) && tiles*m<=40);
    TORCH_CHECK(y.sizes()==at::IntArrayRef({8*m,2048}) && inv.sizes()==at::IntArrayRef({8*m}));
    TORCH_CHECK(p.sizes()==at::IntArrayRef({m,8}) && g.sizes()==at::IntArrayRef({m,1}));
    auto check=[&](const Tensor& x,at::ScalarType type)->P{
        TORCH_CHECK(x.device()==s.device() && x.scalar_type()==type && x.layout()==at::kStrided && x.is_contiguous());
        auto fmt=at_npu::native::custom_ops::get_npu_format(x);
        TORCH_CHECK(fmt==0 || fmt==2);
        auto q=static_cast<P>(x.data_ptr());
        TORCH_CHECK(reinterpret_cast<uintptr_t>(q)%32==0);
        return q;
    };
    auto a=check(y,at::kBFloat16), b=check(inv,at::kInt), c=check(p,mode>=2?at::kFloat:at::kBFloat16);
    auto d=check(s,at::kBFloat16),e=check(g,at::kBFloat16);
    auto x=at::empty({m,2048},s.options());
    auto r=at::empty({mode==0||mode==3?0:m,2048},s.options());
    auto f=static_cast<P>(x.data_ptr()),h=static_cast<P>(r.data_ptr());
    auto stream=c10_npu::getCurrentNPUStream(s.get_device());
    static const auto launch=resolve();
    at_npu::native::OpCommand::RunOpApiV2("Q4Tail",[=](){
        launch(stream.stream(false),a,b,c,d,e,f,h,m,mode,tiles);
        return 0;
    });
    return {x,r};
}
}
TORCH_LIBRARY(q4_merge_tail,m){
    m.def("run(Tensor y, Tensor inv, Tensor p, Tensor shared, Tensor gate, int mode, int tiles) -> (Tensor,Tensor)");
    m.impl("run",c10::DispatchKey::PrivateUse1,TORCH_FN(run));
}
