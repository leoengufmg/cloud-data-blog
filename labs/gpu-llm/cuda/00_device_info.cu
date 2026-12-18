// Day 1 — Read the GPU's specs from the hardware.
#include <cstdio>
#include <cuda_runtime.h>

int main() {
  cudaDeviceProp p;
  cudaGetDeviceProperties(&p, 0);  // device 0 = first GPU
  printf("GPU: %s (compute capability %d.%d)\n", p.name, p.major, p.minor);
  printf("SMs: %d, warp size: %d\n", p.multiProcessorCount, p.warpSize);
  printf("Max threads per block: %d\n", p.maxThreadsPerBlock);
  printf("Registers per SM: %d\n", p.regsPerMultiprocessor);
  printf("Shared memory per SM: %zu KB\n",
         p.sharedMemPerMultiprocessor / 1024);
  printf("L2 cache: %d KB\n", p.l2CacheSize / 1024);
  printf("Global memory: %.1f GB\n", p.totalGlobalMem / 1e9);
}
