// Días 15–16 — Softmax por filas (atención en transformers).
// v1 (dado): un hilo por fila, 3 pasadas (max, sum, normalize). Estable numéricamente.
// v2 (TODO): un bloque por fila + reducciones en shared/warp.
// v3 (TODO): "online softmax" (1 pasada para max+sum) -> base de FlashAttention.
#include "../common/check.cuh"
#include <cfloat>
#include <vector>

__global__ void softmax_naive(const float* x, float* y, int rows, int cols) {
  int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= rows) return;
  const float* xr = x + (size_t)r * cols; float* yr = y + (size_t)r * cols;
  float m = -FLT_MAX; for (int j = 0; j < cols; ++j) m = fmaxf(m, xr[j]);
  float s = 0.f;      for (int j = 0; j < cols; ++j) s += __expf(xr[j] - m);
  for (int j = 0; j < cols; ++j) yr[j] = __expf(xr[j] - m) / s;
}

__global__ void softmax_block(const float* x, float* y, int rows, int cols) {
  // TODO: blockIdx.x = fila; cada hilo recorre j = threadIdx.x; j < cols; j += blockDim.x
  // reduce max -> broadcast, reduce sum -> broadcast, escribe.
}

int main() {
  const int rows = 4096, cols = 1024;
  std::vector<float> x(rows * cols), y(rows * cols), ref(rows * cols);
  fill_random(x.data(), rows * cols);
  for (int r = 0; r < rows; ++r) { float m = -FLT_MAX, s = 0;
    for (int j = 0; j < cols; ++j) m = fmaxf(m, x[r * cols + j]);
    for (int j = 0; j < cols; ++j) s += expf(x[r * cols + j] - m);
    for (int j = 0; j < cols; ++j) ref[r * cols + j] = expf(x[r * cols + j] - m) / s; }
  float *dx, *dy; size_t bytes = x.size() * 4;
  CUDA_CHECK(cudaMalloc(&dx, bytes)); CUDA_CHECK(cudaMalloc(&dy, bytes));
  CUDA_CHECK(cudaMemcpy(dx, x.data(), bytes, cudaMemcpyHostToDevice));
  GpuTimer t;
  t.start(); softmax_naive<<<(rows + 127) / 128, 128>>>(dx, dy, rows, cols); float ms1 = t.stop();
  CUDA_CHECK(cudaMemcpy(y.data(), dy, bytes, cudaMemcpyDeviceToHost));
  printf("naive correct=%d %.3f ms\n", allclose(y.data(), ref.data(), rows * cols, 1e-5f), ms1);
  CUDA_CHECK(cudaMemset(dy, 0, bytes));
  t.start(); softmax_block<<<rows, 256>>>(dx, dy, rows, cols); float ms2 = t.stop();
  CUDA_CHECK(cudaMemcpy(y.data(), dy, bytes, cudaMemcpyDeviceToHost));
  printf("block correct=%d %.3f ms\n", allclose(y.data(), ref.data(), rows * cols, 1e-5f), ms2);
  cudaFree(dx); cudaFree(dy);
}
