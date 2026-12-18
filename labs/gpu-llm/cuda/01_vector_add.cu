// Día 3 — Primer kernel (COMPLETO, úsalo como referencia).
// Conceptos: grid/block/thread, índice global, bounds check, ancho de banda efectivo.
#include "../common/check.cuh"
#include <vector>

__global__ void vector_add(const float* a, const float* b, float* c, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) c[i] = a[i] + b[i];
}

int main() {
  const int n = 1 << 24;
  const size_t bytes = n * sizeof(float);
  std::vector<float> a(n), b(n), c(n), ref(n);
  fill_random(a.data(), n); fill_random(b.data(), n);
  for (int i = 0; i < n; ++i) ref[i] = a[i] + b[i];

  float *da, *db, *dc;
  CUDA_CHECK(cudaMalloc(&da, bytes)); CUDA_CHECK(cudaMalloc(&db, bytes)); CUDA_CHECK(cudaMalloc(&dc, bytes));
  CUDA_CHECK(cudaMemcpy(da, a.data(), bytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(db, b.data(), bytes, cudaMemcpyHostToDevice));

  const int block = 256, grid = (n + block - 1) / block;
  vector_add<<<grid, block>>>(da, db, dc, n);  // warm-up
  CUDA_CHECK(cudaGetLastError());

  GpuTimer t; t.start();
  vector_add<<<grid, block>>>(da, db, dc, n);
  float ms = t.stop();

  CUDA_CHECK(cudaMemcpy(c.data(), dc, bytes, cudaMemcpyDeviceToHost));
  printf("correct=%d  time=%.3f ms  bandwidth=%.1f GB/s\n",
         allclose(c.data(), ref.data(), n), ms, 3.0 * bytes / ms / 1e6);
  // Ejercicio: compara este GB/s con el pico de tu GPU (T4 ≈ 320 GB/s). ¿Qué % logras?
  cudaFree(da); cudaFree(db); cudaFree(dc);
}
