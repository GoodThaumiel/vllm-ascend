cmake_minimum_required(VERSION 3.19)
project(replayssm_310p_prefill_gmm LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(SOC_VERSION Ascend310P3 CACHE STRING "AscendC target")
set(ASCEND_CANN_PACKAGE_PATH /usr/local/Ascend/cann-9.2.1 CACHE PATH "CANN 9.2.1 root")
if(NOT SOC_VERSION MATCHES "^[Aa]scend310[Pp]3$")
  message(FATAL_ERROR "Prefill grouped matmul targets Ascend310P3")
endif()
set(GMM_KERNEL_SOURCE
  "${ASCEND_CANN_PACKAGE_PATH}/opp/built-in/op_impl/ai_core/tbe/impl/ops_transformer/ascendc/quant_grouped_matmul_dequant/op_kernel"
  CACHE PATH "CANN 9.2.1 grouped matmul source")
set(GMM2_ABLATION baseline CACHE STRING "GMM2 isolated experiment")
set_property(CACHE GMM2_ABLATION PROPERTY STRINGS
  baseline reuse-row epi32 both quant8 quant8-epi32 fused-epi quant8-fused-epi quant16-fused-epi
  quant16-fused-epi-panel7 quant16-fused-epi-scale quant16-fused-epi-panel7-scale)
set(GMM2_CUTOFF full CACHE STRING "GMM2 timing prefix: full, quant, cube, or layout")
option(REPLAYSSM_BUILD_PREFILL_ROUTE "Build the 310P prefill MoE routing metadata probe" OFF)
option(REPLAYSSM_GMM1_INDEXED_PROBE "Build GMM1 with indexed INT8 activation loads" OFF)
option(REPLAYSSM_BUILD_GMM1_EXACT_PREQUANT "Build the 310P exact Phase X probe" OFF)
set(gmm2_cutoffs full quant cube layout)
set_property(CACHE GMM2_CUTOFF PROPERTY STRINGS ${gmm2_cutoffs})
list(FIND gmm2_cutoffs "${GMM2_CUTOFF}" gmm2_probe_stage)
if(gmm2_probe_stage LESS 0)
  message(FATAL_ERROR "Unknown GMM2 cutoff: ${GMM2_CUTOFF}")
endif()
if(GMM2_CUTOFF STREQUAL "layout" AND GMM2_ABLATION MATCHES "fused-epi")
  message(FATAL_ERROR "The fused GMM2 epilogue has no separate NZ-to-ND cutoff")
endif()
find_package(Python3 REQUIRED COMPONENTS Interpreter)
find_file(ASCENDC_CMAKE ascendc.cmake
  PATHS "${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/ascendc_kernel_cmake"
        "${ASCEND_CANN_PACKAGE_PATH}/tools/tikcpp/ascendc_kernel_cmake"
  NO_DEFAULT_PATH REQUIRED)
include("${ASCENDC_CMAKE}")

set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS prepare.py prefill_paths.h)
execute_process(COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/prepare.py"
  "${GMM_KERNEL_SOURCE}" "${CMAKE_CURRENT_BINARY_DIR}/source" --gmm2-ablation "${GMM2_ABLATION}"
  COMMAND_ERROR_IS_FATAL ANY)
ascendc_library(replayssm_310p_prefill_gmm_kernel SHARED kernel.cpp)
ascendc_include_directories(replayssm_310p_prefill_gmm_kernel PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/source")
ascendc_compile_options(replayssm_310p_prefill_gmm_kernel PRIVATE --cce-auto-sync=off)
if(gmm2_probe_stage GREATER 0)
  ascendc_compile_definitions(replayssm_310p_prefill_gmm_kernel PRIVATE GMM2_PROBE_STAGE=${gmm2_probe_stage})
endif()

execute_process(COMMAND "${Python3_EXECUTABLE}" -c "import torch; print(torch.utils.cmake_prefix_path)"
  OUTPUT_VARIABLE torch_prefix OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
list(PREPEND CMAKE_PREFIX_PATH "${torch_prefix}")
find_package(Torch REQUIRED)
execute_process(COMMAND "${Python3_EXECUTABLE}" -c
  "import importlib.util; print(importlib.util.find_spec('torch_npu').submodule_search_locations[0])"
  OUTPUT_VARIABLE torch_npu_root OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
find_library(TORCH_NPU_LIB torch_npu PATHS "${torch_npu_root}/lib" NO_DEFAULT_PATH REQUIRED)
set(cann_arch_root "${ASCEND_CANN_PACKAGE_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux")
find_library(ASCENDCL_LIB ascendcl
  PATHS "${ASCEND_CANN_PACKAGE_PATH}/lib64" "${cann_arch_root}/lib64" NO_DEFAULT_PATH REQUIRED)
separate_arguments(torch_cxx_flags NATIVE_COMMAND "${TORCH_CXX_FLAGS}")

add_library(replayssm_310p_prefill_gmm_torch SHARED binding.cpp)
if(REPLAYSSM_GMM1_INDEXED_PROBE)
  ascendc_compile_definitions(replayssm_310p_prefill_gmm_kernel PRIVATE GMM1_INDEXED_PROBE)
  target_compile_definitions(replayssm_310p_prefill_gmm_torch PRIVATE GMM1_INDEXED_PROBE)
endif()
if(gmm2_probe_stage GREATER 0)
  target_compile_definitions(replayssm_310p_prefill_gmm_torch PRIVATE GMM2_PROBE_OP="gmm2_${GMM2_CUTOFF}_probe")
endif()
add_dependencies(replayssm_310p_prefill_gmm_torch replayssm_310p_prefill_gmm_kernel)
target_include_directories(replayssm_310p_prefill_gmm_torch PRIVATE
  "${CMAKE_CURRENT_BINARY_DIR}/include"
  "${CMAKE_CURRENT_BINARY_DIR}/include/replayssm_310p_prefill_gmm_kernel"
  "${ASCEND_CANN_PACKAGE_PATH}/include" "${cann_arch_root}/include"
  "${torch_npu_root}/include" "${torch_npu_root}/.."
  ${TORCH_INCLUDE_DIRS})
target_compile_options(replayssm_310p_prefill_gmm_torch PRIVATE ${torch_cxx_flags})
target_link_libraries(replayssm_310p_prefill_gmm_torch PRIVATE
  replayssm_310p_prefill_gmm_kernel ${TORCH_LIBRARIES} "${TORCH_NPU_LIB}" "${ASCENDCL_LIB}")
set_target_properties(replayssm_310p_prefill_gmm_torch PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/$<0:>"
  BUILD_RPATH "$ORIGIN/lib"
  INSTALL_RPATH "$ORIGIN/lib"
  BUILD_RPATH_USE_ORIGIN TRUE
  SKIP_BUILD_RPATH FALSE
  BUILD_WITH_INSTALL_RPATH FALSE)
target_link_options(replayssm_310p_prefill_gmm_torch PRIVATE
  "LINKER:--enable-new-dtags" "LINKER:-rpath,$ORIGIN/lib")

if(REPLAYSSM_BUILD_PREFILL_ROUTE)
  ascendc_library(prefill_310p_route_kernel SHARED route_kernel.cpp)
  ascendc_compile_options(prefill_310p_route_kernel PRIVATE --cce-auto-sync=off)
  add_library(prefill_310p_route_torch SHARED route_binding.cpp)
  add_dependencies(prefill_310p_route_torch prefill_310p_route_kernel)
  target_include_directories(prefill_310p_route_torch PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/include"
    "${CMAKE_CURRENT_BINARY_DIR}/include/prefill_310p_route_kernel"
    "${ASCEND_CANN_PACKAGE_PATH}/include" "${cann_arch_root}/include"
    "${torch_npu_root}/include" "${torch_npu_root}/.." ${TORCH_INCLUDE_DIRS})
  target_compile_options(prefill_310p_route_torch PRIVATE ${torch_cxx_flags})
  target_link_libraries(prefill_310p_route_torch PRIVATE
    prefill_310p_route_kernel ${TORCH_LIBRARIES} "${TORCH_NPU_LIB}" "${ASCENDCL_LIB}")
  set_target_properties(prefill_310p_route_torch PROPERTIES
    BUILD_RPATH "$ORIGIN/lib" INSTALL_RPATH "$ORIGIN/lib" BUILD_RPATH_USE_ORIGIN TRUE)
  target_link_options(prefill_310p_route_torch PRIVATE
    "LINKER:--enable-new-dtags" "LINKER:-rpath,$ORIGIN/lib")
endif()

if(REPLAYSSM_BUILD_GMM1_EXACT_PREQUANT)
  ascendc_library(replayssm_310p_gmm1_exact_kernel SHARED exact_prequant_kernel.cpp)
  ascendc_compile_options(replayssm_310p_gmm1_exact_kernel PRIVATE --cce-auto-sync=off)
  add_library(replayssm_310p_gmm1_exact_torch SHARED exact_prequant_binding.cpp)
  add_dependencies(replayssm_310p_gmm1_exact_torch replayssm_310p_gmm1_exact_kernel)
  target_include_directories(replayssm_310p_gmm1_exact_torch PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/include"
    "${CMAKE_CURRENT_BINARY_DIR}/include/replayssm_310p_gmm1_exact_kernel"
    "${ASCEND_CANN_PACKAGE_PATH}/include" "${cann_arch_root}/include"
    "${torch_npu_root}/include" "${torch_npu_root}/.." ${TORCH_INCLUDE_DIRS})
  target_compile_options(replayssm_310p_gmm1_exact_torch PRIVATE ${torch_cxx_flags})
  target_link_libraries(replayssm_310p_gmm1_exact_torch PRIVATE
    replayssm_310p_gmm1_exact_kernel ${TORCH_LIBRARIES} "${TORCH_NPU_LIB}" "${ASCENDCL_LIB}")
  set_target_properties(replayssm_310p_gmm1_exact_torch PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/$<0:>"
    BUILD_RPATH "$ORIGIN/lib" INSTALL_RPATH "$ORIGIN/lib" BUILD_RPATH_USE_ORIGIN TRUE)
  target_link_options(replayssm_310p_gmm1_exact_torch PRIVATE
    "LINKER:--enable-new-dtags" "LINKER:-rpath,$ORIGIN/lib")
endif()
