#pragma once
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

#define CUDA_CHECK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
  fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); \
  std::exit(1); } } while (0)

// Mide tiempo en GPU con cudaEvents (no con chrono: los kernels son asíncronos).
struct GpuTimer {
  cudaEvent_t s, e;
  GpuTimer() { cudaEventCreate(&s); cudaEventCreate(&e); }
  ~GpuTimer() { cudaEventDestroy(s); cudaEventDestroy(e); }
  void start() { cudaEventRecord(s); }
  float stop() { cudaEventRecord(e); cudaEventSynchronize(e); float ms; cudaEventElapsedTime(&ms, s, e); return ms; }
};

inline bool allclose(const float* a, const float* b, int n, float atol = 1e-3f, float rtol = 1e-3f) {
  for (int i = 0; i < n; ++i)
    if (std::fabs(a[i] - b[i]) > atol + rtol * std::fabs(b[i])) {
      fprintf(stderr, "mismatch at %d: got %f expected %f\n", i, a[i], b[i]);
      return false;
    }
  return true;
}

inline void fill_random(float* x, int n) { for (int i = 0; i < n; ++i) x[i] = (float)rand() / RAND_MAX - 0.5f; }
