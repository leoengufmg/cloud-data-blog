cmake_minimum_required(VERSION 3.20)
# Must be set before project(): CMake otherwise fills in the compiler's default architecture.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 75 86 89)   # T4 (Colab/Kaggle), Ampere, Ada
endif()
project(minigpt_cuda LANGUAGES CXX CUDA)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -lineinfo")
include_directories(src ref)
enable_testing()

# All kernels (src/kernels/*.cu, declared in src/kernels/*.cuh) go into one static library.
file(GLOB KERNEL_SOURCES CONFIGURE_DEPENDS src/kernels/*.cu)
if(KERNEL_SOURCES)
  add_library(minigpt STATIC ${KERNEL_SOURCES})
  set(MINIGPT_LIB minigpt)
endif()

function(minigpt_executable name src)
  add_executable(${name} ${src})
  if(MINIGPT_LIB)
    target_link_libraries(${name} PRIVATE ${MINIGPT_LIB})
  endif()
endfunction()

# Every tests/test_*.cu becomes an executable and a CTest test.
file(GLOB TEST_SOURCES CONFIGURE_DEPENDS tests/test_*.cu)
foreach(src ${TEST_SOURCES})
  get_filename_component(name ${src} NAME_WE)
  minigpt_executable(${name} ${src})
  add_test(NAME ${name} COMMAND ${name})
endforeach()

# Every bench/bench_*.cu becomes a benchmark executable.
file(GLOB BENCH_SOURCES CONFIGURE_DEPENDS bench/bench_*.cu)
foreach(src ${BENCH_SOURCES})
  get_filename_component(name ${src} NAME_WE)
  minigpt_executable(${name} ${src})
endforeach()

# Optional cuBLAS baseline for the register-tiled matmul benchmark (Day 10). Off by default so
# the project needs nothing beyond the CUDA runtime: cmake -B build -DMINIGPT_WITH_CUBLAS=ON
option(MINIGPT_WITH_CUBLAS "Add a cuBLAS SGEMM baseline to bench_matmul_regtiled" OFF)
if(MINIGPT_WITH_CUBLAS AND TARGET bench_matmul_regtiled)
  find_package(CUDAToolkit REQUIRED)
  target_compile_definitions(bench_matmul_regtiled PRIVATE MINIGPT_WITH_CUBLAS)
  target_link_libraries(bench_matmul_regtiled PRIVATE CUDA::cublas)
endif()

# Programs added later in the roadmap.
foreach(prog train sample)
  if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/src/${prog}.cu)
    minigpt_executable(${prog} src/${prog}.cu)
  endif()
endforeach()
