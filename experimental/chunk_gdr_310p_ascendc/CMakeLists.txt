cmake_minimum_required(VERSION 3.19)
project(replayssm_310p_compute_wy LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(SOC_VERSION "Ascend310P3" CACHE STRING "AscendC compiler SoC")
set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/cann-9.2.1" CACHE PATH "CANN root")
option(REPLAYSSM_WY_RAW_INPUT "Pad contiguous varlen GDN inputs inside WY" OFF)
set(REPLAYSSM_WY_RHS_PAD_FLOATS 0 CACHE STRING "Extra FP32 elements between RHS rows")
if(NOT REPLAYSSM_WY_RHS_PAD_FLOATS MATCHES "^(0|8|24)$")
  message(FATAL_ERROR "Choose 0, 8 or 24 floats of row padding")
endif()
option(REPLAYSSM_WY_PAIRED "Solve the WY right-hand sides together in FP32" OFF)
option(REPLAYSSM_WY_GRAM_SINGLE_STAGING "Ablation: share read-only GM staging for WY Gram operands" OFF)
option(REPLAYSSM_WY_REUSE_GRAM_PER_KEY_HEAD "Ablation: reuse the WY Gram across value heads" OFF)
option(REPLAYSSM_WY_BATCH_SOLVE_COLUMNS "Ablation: prepare eight WY solve columns at once" OFF)
option(REPLAYSSM_WY_SOLVE_SUFFIX "Ablation: gather and broadcast only the active suffix of each WY column batch" OFF)
option(REPLAYSSM_WY_TRIM_PADDED_SOLVE "Ablation: skip paired solve updates for padding rows" OFF)
option(REPLAYSSM_WY_LOAD_K_ONCE "Ablation: load both K slices with one strided copy" OFF)
option(REPLAYSSM_WY_OVERLAP_OUTPUT_CAST "Ablation: cast U during the W store" OFF)
option(REPLAYSSM_WY_REUSE_BETA_BROADCAST "Ablation: reuse expanded beta for K, Gram, and U" OFF)
option(REPLAYSSM_WY_EARLY_K_STORE "Ablation: write K from the WY input tile before reusing its UB" OFF)
option(REPLAYSSM_WY_BLOCKED_SOLVE "Ablation: use a packed Cube update between two WY diagonal solves" OFF)
if(REPLAYSSM_WY_RAW_INPUT AND (NOT REPLAYSSM_WY_PAIRED OR REPLAYSSM_WY_TRIM_PADDED_SOLVE
                              OR REPLAYSSM_WY_BLOCKED_SOLVE OR REPLAYSSM_WY_LOAD_K_ONCE))
  message(FATAL_ERROR "WY raw-input ablation requires the paired vector path with per-slice K loads")
endif()
if(NOT REPLAYSSM_WY_RHS_PAD_FLOATS STREQUAL "0" AND
   (NOT REPLAYSSM_WY_PAIRED OR REPLAYSSM_WY_BLOCKED_SOLVE OR REPLAYSSM_WY_TRIM_PADDED_SOLVE))
  message(FATAL_ERROR "This RHS layout sweep requires only the paired vector solve without trim")
endif()
set(REPLAYSSM_WY_STAGE_CUTOFF full CACHE STRING "WY timing-only prefix: full, gram, rhs, or solve")
set_property(CACHE REPLAYSSM_WY_STAGE_CUTOFF PROPERTY STRINGS full gram rhs solve)
if(NOT REPLAYSSM_WY_STAGE_CUTOFF MATCHES "^(full|gram|rhs|solve)$")
  message(FATAL_ERROR "Unknown WY stage cutoff: ${REPLAYSSM_WY_STAGE_CUTOFF}")
endif()
if(NOT REPLAYSSM_WY_STAGE_CUTOFF STREQUAL "full" AND NOT REPLAYSSM_WY_PAIRED)
  message(FATAL_ERROR "WY timing-only stages require the paired path")
endif()
if(REPLAYSSM_WY_REUSE_GRAM_PER_KEY_HEAD AND NOT REPLAYSSM_WY_PAIRED)
  message(FATAL_ERROR "WY Gram reuse requires the paired path")
endif()
if(REPLAYSSM_WY_BATCH_SOLVE_COLUMNS AND NOT REPLAYSSM_WY_PAIRED)
  message(FATAL_ERROR "WY solve column batching requires the paired path")
endif()
if(REPLAYSSM_WY_SOLVE_SUFFIX AND NOT REPLAYSSM_WY_BATCH_SOLVE_COLUMNS)
  message(FATAL_ERROR "WY solve suffix requires batched column preparation")
endif()
if(REPLAYSSM_WY_BLOCKED_SOLVE AND NOT REPLAYSSM_WY_PAIRED)
  message(FATAL_ERROR "WY blocked solve requires the paired path")
endif()
if(REPLAYSSM_WY_REUSE_BETA_BROADCAST AND NOT REPLAYSSM_WY_PAIRED)
  message(FATAL_ERROR "WY beta broadcast reuse requires the paired path")
endif()
if(REPLAYSSM_WY_EARLY_K_STORE AND
   (NOT REPLAYSSM_WY_PAIRED OR NOT REPLAYSSM_WY_STAGE_CUTOFF STREQUAL "full"))
  message(FATAL_ERROR "WY early K store requires the complete paired path")
endif()
if(REPLAYSSM_WY_OVERLAP_OUTPUT_CAST AND
   (NOT REPLAYSSM_WY_PAIRED OR NOT REPLAYSSM_WY_STAGE_CUTOFF STREQUAL "full"))
  message(FATAL_ERROR "WY output overlap requires the complete paired path")
endif()
if(REPLAYSSM_WY_TRIM_PADDED_SOLVE AND
   (NOT REPLAYSSM_WY_PAIRED OR NOT REPLAYSSM_WY_STAGE_CUTOFF STREQUAL "full"))
  message(FATAL_ERROR "WY padded solve trimming requires the complete paired path")
endif()
option(REPLAYSSM_BUILD_PREFILL_CONV "Build the tiled 310P prefill convolution" OFF)
option(REPLAYSSM_BUILD_PREFILL_GATED_NORM "Build the 310P prefill gated RMSNorm probe" OFF)
option(REPLAYSSM_GATED_NORM_PREFETCH "Prefetch the next gated RMSNorm input tile" OFF)
option(REPLAYSSM_BUILD_PREFILL_Q_NORM "Build the 310P prefill Q RMSNorm probe" OFF)
option(REPLAYSSM_BUILD_PREFILL_HIDDEN_NORM "Build the 310P hidden-size RMSNorm probe" OFF)
option(REPLAYSSM_CONV_PREFETCH "Ablation: prefetch the next Conv1d input tile into UB" OFF)
option(REPLAYSSM_CONV_STRIDED_INPUT "Allow prefill Conv1d to read an aligned projection view" OFF)
option(REPLAYSSM_CONV_INDEXED_INPUT "Build the indexed prefill Conv1d ablation" OFF)
option(REPLAYSSM_CONV_SPLIT_OUTPUT "Build the direct Q/K/V writeback ablation" OFF)
set(REPLAYSSM_CONV_TILE_ROWS 32 CACHE STRING "310P prefill Conv1d rows per tile")
set_property(CACHE REPLAYSSM_CONV_TILE_ROWS PROPERTY STRINGS 32 48 64)
if(NOT REPLAYSSM_CONV_TILE_ROWS MATCHES "^(32|48|64)$")
  message(FATAL_ERROR "Expected a prefill Conv1d tile of 32, 48 or 64 rows")
endif()
if(NOT SOC_VERSION MATCHES "^[Aa]scend310[Pp]3$")
  message(FATAL_ERROR "Compute WY targets Ascend310P3")
endif()

find_file(ASCENDC_CMAKE ascendc.cmake
  PATHS "${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/ascendc_kernel_cmake"
        "${ASCEND_CANN_PACKAGE_PATH}/tools/tikcpp/ascendc_kernel_cmake"
  NO_DEFAULT_PATH REQUIRED)
include("${ASCENDC_CMAKE}")
ascendc_library(replayssm_310p_compute_wy_kernel SHARED
  kernels/replayssm_310p_compute_wy.cpp)
ascendc_compile_definitions(replayssm_310p_compute_wy_kernel PRIVATE HAVE_WORKSPACE HAVE_TILING)
if(REPLAYSSM_WY_RAW_INPUT)
  ascendc_compile_definitions(replayssm_310p_compute_wy_kernel PRIVATE REPLAYSSM_WY_RAW_INPUT)
endif()
ascendc_compile_definitions(replayssm_310p_compute_wy_kernel PRIVATE REPLAYSSM_WY_RHS_PAD_FLOATS=${REPLAYSSM_WY_RHS_PAD_FLOATS})
if(REPLAYSSM_WY_PAIRED)
  ascendc_compile_definitions(replayssm_310p_compute_wy_kernel PRIVATE REPLAYSSM_WY_PAIRED)
endif()
if(REPLAYSSM_WY_GRAM_SINGLE_STAGING)
  ascendc_compile_definitions(replayssm_310p_compute_wy_kernel PRIVATE REPLAYSSM_WY_GRAM_SINGLE_STAGING)
endif()
if(REPLAYSSM_WY_REUSE_GRAM_PER_KEY_HEAD)
  ascendc_compile_definitions(replayssm_310p_compute_wy_kernel PRIVATE REPLAYSSM_WY_REUSE_GRAM_PER_KEY_HEAD)
endif()
if(REPLAYSSM_WY_BATCH_SOLVE_COLUMNS)
  ascendc_compile_definitions(replayssm_310p_compute_wy_kernel PRIVATE REPLAYSSM_WY_BATCH_SOLVE_COLUMNS)
endif()
if(REPLAYSSM_WY_SOLVE_SUFFIX)
  ascendc_compile_definitions(replayssm_310p_compute_wy_kernel PRIVATE REPLAYSSM_WY_SOLVE_SUFFIX)
endif()
if(REPLAYSSM_WY_TRIM_PADDED_SOLVE)
  ascendc_compile_definitions(replayssm_310p_compute_wy_kernel PRIVATE REPLAYSSM_WY_TRIM_PADDED_SOLVE)
endif()
if(REPLAYSSM_WY_LOAD_K_ONCE)
  ascendc_compile_definitions(replayssm_310p_compute_wy_kernel PRIVATE REPLAYSSM_WY_LOAD_K_ONCE)
endif()
if(REPLAYSSM_WY_OVERLAP_OUTPUT_CAST)
  ascendc_compile_definitions(replayssm_310p_compute_wy_kernel PRIVATE REPLAYSSM_WY_OVERLAP_OUTPUT_CAST)
endif()
if(REPLAYSSM_WY_REUSE_BETA_BROADCAST)
  ascendc_compile_definitions(replayssm_310p_compute_wy_kernel PRIVATE REPLAYSSM_WY_REUSE_BETA_BROADCAST)
endif()
if(REPLAYSSM_WY_EARLY_K_STORE)
  ascendc_compile_definitions(replayssm_310p_compute_wy_kernel PRIVATE REPLAYSSM_WY_EARLY_K_STORE)
endif()
if(REPLAYSSM_WY_BLOCKED_SOLVE)
  ascendc_compile_definitions(replayssm_310p_compute_wy_kernel PRIVATE REPLAYSSM_WY_BLOCKED_SOLVE)
endif()
if(NOT REPLAYSSM_WY_STAGE_CUTOFF STREQUAL "full")
  string(TOUPPER "${REPLAYSSM_WY_STAGE_CUTOFF}" wy_stage)
  ascendc_compile_definitions(replayssm_310p_compute_wy_kernel PRIVATE "REPLAYSSM_WY_STOP_${wy_stage}")
endif()
ascendc_compile_options(replayssm_310p_compute_wy_kernel PRIVATE --cce-auto-sync=off)

find_package(Python3 REQUIRED COMPONENTS Interpreter)
execute_process(
  COMMAND "${Python3_EXECUTABLE}" -c "import torch; print(torch.utils.cmake_prefix_path)"
  OUTPUT_VARIABLE torch_prefix OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
list(PREPEND CMAKE_PREFIX_PATH "${torch_prefix}")
find_package(Torch REQUIRED)
execute_process(
  COMMAND "${Python3_EXECUTABLE}" -c "from importlib.util import find_spec; print(find_spec('torch_npu').submodule_search_locations[0])"
  OUTPUT_VARIABLE torch_npu_root OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)

find_library(TORCH_NPU_LIB torch_npu PATHS "${torch_npu_root}/lib" NO_DEFAULT_PATH REQUIRED)
set(cann_arch_root "${ASCEND_CANN_PACKAGE_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux")
set(cann_lib_paths "${ASCEND_CANN_PACKAGE_PATH}/lib64" "${cann_arch_root}/lib64")
find_library(ASCENDCL_LIB ascendcl PATHS ${cann_lib_paths} NO_DEFAULT_PATH REQUIRED)
find_library(TILING_API_LIB tiling_api PATHS ${cann_lib_paths} NO_DEFAULT_PATH REQUIRED)
find_library(PLATFORM_LIB platform PATHS ${cann_lib_paths} NO_DEFAULT_PATH REQUIRED)
find_library(REGISTER_LIB register PATHS ${cann_lib_paths} NO_DEFAULT_PATH REQUIRED)
find_library(ASCENDALOG_LIB ascendalog PATHS ${cann_lib_paths} NO_DEFAULT_PATH REQUIRED)
separate_arguments(torch_cxx_flags NATIVE_COMMAND "${TORCH_CXX_FLAGS}")

function(add_prefill_torch_library target binding)
  add_library(${target} SHARED "${binding}")
  add_dependencies(${target} ${target}_kernel)
  target_include_directories(${target} PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/include"
    "${CMAKE_CURRENT_BINARY_DIR}/include/${target}_kernel"
    "${ASCEND_CANN_PACKAGE_PATH}/include"
    "${cann_arch_root}/include"
    "${cann_arch_root}/ascendc/include"
    "${cann_arch_root}/ascendc/include/highlevel_api"
    "${cann_arch_root}/ascendc/include/highlevel_api/lib"
    "${cann_arch_root}/ascendc/include/highlevel_api/impl"
    "${cann_arch_root}/ascendc/include/highlevel_api/tiling"
    "${torch_npu_root}/include"
    "${torch_npu_root}/.."
    ${TORCH_INCLUDE_DIRS})
  target_compile_options(${target} PRIVATE ${torch_cxx_flags})
  target_link_libraries(${target} PRIVATE
    ${target}_kernel ${TORCH_LIBRARIES} "${TORCH_NPU_LIB}" "${ASCENDCL_LIB}"
    "${TILING_API_LIB}" "${PLATFORM_LIB}" "${REGISTER_LIB}" "${ASCENDALOG_LIB}")
  set_target_properties(${target} PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/$<0:>"
    BUILD_RPATH "$ORIGIN/lib;$ORIGIN"
    INSTALL_RPATH "$ORIGIN/lib;$ORIGIN"
    BUILD_RPATH_USE_ORIGIN TRUE
    SKIP_BUILD_RPATH FALSE
    BUILD_WITH_INSTALL_RPATH FALSE)
  # Emit the kernel search path even if CANN or the build cache sets CMAKE_SKIP_RPATH.
  target_link_options(${target} PRIVATE
    "LINKER:--enable-new-dtags"
    "LINKER:-rpath,$ORIGIN/lib:$ORIGIN")
endfunction()

add_prefill_torch_library(replayssm_310p_compute_wy binding.cpp)
if(REPLAYSSM_WY_RAW_INPUT)
  target_compile_definitions(replayssm_310p_compute_wy PRIVATE REPLAYSSM_WY_RAW_INPUT)
endif()
target_compile_definitions(replayssm_310p_compute_wy PRIVATE REPLAYSSM_WY_RHS_PAD_FLOATS=${REPLAYSSM_WY_RHS_PAD_FLOATS})
if(REPLAYSSM_WY_TRIM_PADDED_SOLVE)
  target_compile_definitions(replayssm_310p_compute_wy PRIVATE REPLAYSSM_WY_TRIM_PADDED_SOLVE)
endif()

if(REPLAYSSM_BUILD_PREFILL_CONV)
  ascendc_library(prefill_310p_conv_kernel SHARED conv_kernel.cpp)
  ascendc_compile_definitions(prefill_310p_conv_kernel PRIVATE
    "REPLAYSSM_CONV_TILE_ROWS=${REPLAYSSM_CONV_TILE_ROWS}")
  if(REPLAYSSM_CONV_PREFETCH)
    ascendc_compile_definitions(prefill_310p_conv_kernel PRIVATE REPLAYSSM_CONV_PREFETCH)
  endif()
  ascendc_compile_options(prefill_310p_conv_kernel PRIVATE --cce-auto-sync=off)
  add_prefill_torch_library(prefill_310p_conv conv_binding.cpp)
  if(REPLAYSSM_CONV_SPLIT_OUTPUT)
    target_compile_definitions(prefill_310p_conv PRIVATE REPLAYSSM_CONV_SPLIT_OUTPUT)
  endif()
  if(REPLAYSSM_CONV_STRIDED_INPUT)
    target_compile_definitions(prefill_310p_conv PRIVATE REPLAYSSM_CONV_STRIDED_INPUT)
  endif()
  if(REPLAYSSM_CONV_INDEXED_INPUT)
    target_compile_definitions(prefill_310p_conv PRIVATE REPLAYSSM_CONV_INDEXED_INPUT)
  endif()
endif()

if(REPLAYSSM_BUILD_PREFILL_GATED_NORM)
  ascendc_library(prefill_310p_gated_norm_kernel SHARED gated_norm_kernel.cpp)
  if(REPLAYSSM_GATED_NORM_PREFETCH)
    ascendc_compile_definitions(prefill_310p_gated_norm_kernel PRIVATE REPLAYSSM_GATED_NORM_PREFETCH)
  endif()
  ascendc_compile_options(prefill_310p_gated_norm_kernel PRIVATE --cce-auto-sync=off)
  add_prefill_torch_library(prefill_310p_gated_norm gated_norm_binding.cpp)
endif()

if(REPLAYSSM_BUILD_PREFILL_Q_NORM)
  ascendc_library(prefill_310p_q_norm_kernel SHARED q_norm_kernel.cpp)
  ascendc_compile_options(prefill_310p_q_norm_kernel PRIVATE --cce-auto-sync=off)
  add_prefill_torch_library(prefill_310p_q_norm q_norm_binding.cpp)
endif()

if(REPLAYSSM_BUILD_PREFILL_HIDDEN_NORM)
  ascendc_library(prefill_310p_hidden_norm_kernel SHARED hidden_norm_kernel.cpp)
  ascendc_compile_options(prefill_310p_hidden_norm_kernel PRIVATE --cce-auto-sync=off)
  add_prefill_torch_library(prefill_310p_hidden_norm hidden_norm_binding.cpp)
endif()
