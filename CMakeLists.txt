cmake_minimum_required(VERSION 3.24)

# Multi-architecture default BEFORE project() so CMake does not fall back to sm_75:
# Ampere (sm_86), Ada (sm_89), Blackwell (sm_120)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES "86;89;120")
endif()

project(p384_ed448_subwarp_rho LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

option(P384_ENABLE_PTXAS_VERBOSE "Print ptxas register and local-memory statistics" ON)
option(P384_ENABLE_BMI2_ADX "Enable -mbmi2 -madx on x86-64 GCC/Clang builds (even when MARCH_NATIVE=OFF)" ON)
option(P384_ENABLE_MARCH_NATIVE "Enable -march=native on GCC/Clang host builds" OFF)
option(P384_BUILD_TESTS "Build Phase 1 CPU+GPU bit-exact verification suite" ON)

find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)
find_package(OpenMP QUIET)

set(_P384_IS_X86_64 FALSE)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
  set(_P384_IS_X86_64 TRUE)
endif()

if(P384_ENABLE_PTXAS_VERBOSE)
  add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:--ptxas-options=-v>)
endif()

add_compile_options(
  $<$<COMPILE_LANGUAGE:CUDA>:-O3>
  $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>
  $<$<COMPILE_LANGUAGE:CUDA>:--threads=0>
  $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall>
  $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wextra>
  $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Werror>
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:GNU,Clang>>:-O3>
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:GNU,Clang>>:-Wall>
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:GNU,Clang>>:-Wextra>
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:GNU,Clang>>:-Werror>
)

if(P384_ENABLE_MARCH_NATIVE)
  add_compile_options(
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:GNU,Clang>>:-march=native>
    $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CXX_COMPILER_ID:GNU,Clang>>:-Xcompiler=-march=native>
  )
elseif(P384_ENABLE_BMI2_ADX AND _P384_IS_X86_64)
  add_compile_options(
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:GNU,Clang>>:-mbmi2>
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:GNU,Clang>>:-madx>
    $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CXX_COMPILER_ID:GNU,Clang>>:-Xcompiler=-mbmi2>
    $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CXX_COMPILER_ID:GNU,Clang>>:-Xcompiler=-madx>
  )
endif()

set(P384_INCLUDE_DIRS "${CMAKE_CURRENT_SOURCE_DIR}/src")

# Isolated Phase 1 field microbenchmarks (1T vs P5-2T across P-384, Ed448, BLS12-381)
add_executable(bench_fields_gpu
  src/kernels/bench_fields_gpu.cu
)
target_include_directories(bench_fields_gpu PRIVATE ${P384_INCLUDE_DIRS})
target_link_libraries(bench_fields_gpu PRIVATE CUDA::cudart Threads::Threads ${CMAKE_DL_LIBS})

# Phase 2 full Pollard rho walk benchmarks, geometry sweep, A/B/C overhead & Z/2 vs Z/6 cycle law
add_executable(bench_walks_gpu
  src/kernels/bench_walks_gpu.cu
)
target_include_directories(bench_walks_gpu PRIVATE ${P384_INCLUDE_DIRS})
target_link_libraries(bench_walks_gpu PRIVATE CUDA::cudart Threads::Threads ${CMAKE_DL_LIBS})
if(OpenMP_CXX_FOUND)
  target_compile_options(bench_walks_gpu PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fopenmp>)
  target_link_libraries(bench_walks_gpu PRIVATE OpenMP::OpenMP_CXX)
endif()

# Phase 2 end-to-end bounded-interval GPU Pollard Kangaroo solver (P-384, Ed448, BLS12-381)
add_executable(kangaroo_384_448
  src/kangaroo/kangaroo_384_448.cu
)
target_include_directories(kangaroo_384_448 PRIVATE ${P384_INCLUDE_DIRS})
target_link_libraries(kangaroo_384_448 PRIVATE CUDA::cudart Threads::Threads)
if(OpenMP_CXX_FOUND)
  target_compile_options(kangaroo_384_448 PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fopenmp>)
  target_link_libraries(kangaroo_384_448 PRIVATE OpenMP::OpenMP_CXX)
endif()

# Symmetric x86-64 (-mbmi2 -madx, portable fallback) multi-thread CPU baseline & self-test
add_executable(bench_cpu_384_448
  src/cpu_baseline/bench_cpu_384_448.cpp
)
target_include_directories(bench_cpu_384_448 PRIVATE ${P384_INCLUDE_DIRS})
target_link_libraries(bench_cpu_384_448 PRIVATE Threads::Threads)
if(OpenMP_CXX_FOUND)
  target_link_libraries(bench_cpu_384_448 PRIVATE OpenMP::OpenMP_CXX)
endif()

# Reproducible free-module escape-kick 4-cycle re-entry simulator (CPU-only)
add_executable(sim_escape_kick
  src/cpu_baseline/sim_escape_kick.cpp
)
target_link_libraries(sim_escape_kick PRIVATE Threads::Threads)
if(OpenMP_CXX_FOUND)
  target_link_libraries(sim_escape_kick PRIVATE OpenMP::OpenMP_CXX)
endif()

# Gate 1 & Gate 2 CPU+GPU verification suites (both support --cpu-only without GPU)
include(CTest)
if(P384_BUILD_TESTS)
  add_test(NAME cpu_baseline_selftest COMMAND bench_cpu_384_448 --self-test)
  add_executable(test_fields_gpu
    tests/test_fields_gpu.cu
  )
  target_include_directories(test_fields_gpu PRIVATE ${P384_INCLUDE_DIRS})
  target_link_libraries(test_fields_gpu PRIVATE CUDA::cudart Threads::Threads)
  if(OpenMP_CXX_FOUND)
    target_compile_options(test_fields_gpu PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fopenmp>)
    target_link_libraries(test_fields_gpu PRIVATE OpenMP::OpenMP_CXX)
  endif()
  add_test(NAME gate1_fields_cpu_only COMMAND test_fields_gpu --cpu-only)
  add_test(NAME gate1_fields_gpu COMMAND test_fields_gpu)

  add_executable(test_walks_gpu
    tests/test_walks_gpu.cu
  )
  target_include_directories(test_walks_gpu PRIVATE ${P384_INCLUDE_DIRS})
  target_link_libraries(test_walks_gpu PRIVATE CUDA::cudart Threads::Threads)
  if(OpenMP_CXX_FOUND)
    target_compile_options(test_walks_gpu PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fopenmp>)
    target_link_libraries(test_walks_gpu PRIVATE OpenMP::OpenMP_CXX)
  endif()
  add_test(NAME gate2_walks_cpu_only COMMAND test_walks_gpu --cpu-only)
  add_test(NAME gate2_walks_gpu COMMAND test_walks_gpu)
  add_test(NAME gate2_walks_zero_dp_fail COMMAND test_walks_gpu --test-zero-dp-fail)
  set_tests_properties(gate2_walks_zero_dp_fail PROPERTIES WILL_FAIL TRUE)
  add_test(NAME gate2_kangaroo_selftest COMMAND kangaroo_384_448 --quick-self-test)
endif()

message(STATUS "p384-ed448-subwarp-rho configured: CUDA archs=${CMAKE_CUDA_ARCHITECTURES}, bmi2+adx=${P384_ENABLE_BMI2_ADX}, march=native=${P384_ENABLE_MARCH_NATIVE}")
