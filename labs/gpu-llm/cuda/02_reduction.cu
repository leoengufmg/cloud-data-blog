// Días 8–9 — Reducción (suma). Clásico de entrevista.
// v1 (dado): atomicAdd global  -> correcto pero lento (contención).
// v2 (TODO): árbol en shared memory + __syncthreads().
// v3 (TODO): warp shuffle (__shfl_down_sync) + un atomicAdd por bloque.
#include "../common/check.cuh"
#include <vector>

__global__ void reduce_atomic(const float* x, float* out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) atomicAdd(out, x[i]);
}

__global__ void reduce_shared(const float* x, float* out, int n) {
  extern __shared__ float s[];
  // TODO: cargar x[i] (o 0) en s[threadIdx.x], __syncthreads(),
  // luego for (stride = blockDim.x/2; stride > 0; stride >>= 1) { ... }
  // y que el hilo 0 haga atomicAdd(out, s[0]).
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
  for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
  return v;
}

__global__ void reduce_warp(const float* x, float* out, int n) {
  // TODO: grid-stride loop para acumular en registro, warp_reduce_sum,
  // guardar un valor por warp en shared, reducir el warp 0, atomicAdd.
}

float run(void (*k)(const float*, float*, int), const float* dx, float* dout, int n, size_t smem, float* ms) {
  CUDA_CHECK(cudaMemset(dout, 0, sizeof(float)));
  GpuTimer t; t.start();
  k<<<(n + 255) / 256, 256, smem>>>(dx, dout, n);
  *ms = t.stop(); CUDA_CHECK(cudaGetLastError());
  float h; CUDA_CHECK(cudaMemcpy(&h, dout, sizeof(float), cudaMemcpyDeviceToHost));
  return h;
}

int main() {
  const int n = 1 << 24;
  std::vector<float> x(n); fill_random(x.data(), n);
  double ref = 0; for (float v : x) ref += v;
  float *dx, *dout;
  CUDA_CHECK(cudaMalloc(&dx, n * sizeof(float))); CUDA_CHECK(cudaMalloc(&dout, sizeof(float)));
  CUDA_CHECK(cudaMemcpy(dx, x.data(), n * sizeof(float), cudaMemcpyHostToDevice));
  float ms;
  float r1 = run(reduce_atomic, dx, dout, n, 0, &ms);           printf("atomic : %f (ref %f) %.3f ms\n", r1, ref, ms);
  float r2 = run(reduce_shared, dx, dout, n, 256 * 4, &ms);     printf("shared : %f %.3f ms\n", r2, ms);
  float r3 = run(reduce_warp,   dx, dout, n, 32 * 4, &ms);      printf("warp   : %f %.3f ms\n", r3, ms);
  // Pregunta: ¿por qué el resultado float difiere levemente del double? (orden no asociativo)
  cudaFree(dx); cudaFree(dout);
}
