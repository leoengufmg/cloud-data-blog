cmake_minimum_required(VERSION 3.20)
project(gpu_llm_kernels LANGUAGES CXX CUDA)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
# 75 = T4 (Colab/Kaggle gratis), 86 = RTX 30xx/A10, 89 = RTX 40xx/L4
set(CMAKE_CUDA_ARCHITECTURES 75 86 89)
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -lineinfo")  # para Nsight Compute
foreach(k 00_device_info 01_vector_add 02_reduction 03_matmul 04_softmax)
  add_executable(${k} cuda/${k}.cu)
endforeach()
