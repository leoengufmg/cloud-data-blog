// Días 10–12 — GEMM: el corazón del entrenamiento de LLMs.
// v1 (dado): naive, cada hilo un C[row][col] leyendo de memoria global.
// v2 (TODO): tiling en shared memory (TILE x TILE).
// v3 (stretch): cada hilo calcula 4x4 salidas (register tiling) / probar cuBLAS como techo.
#include "../common/check.cuh"
#include <vector>
#define TILE 16

__global__ void matmul_naive(const float* A, const float* B, float* C, int M, int N, int K) {
  int row = blockIdx.y * blockDim.y + threadIdx.y;
  int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (row < M && col < N) {
    float acc = 0.f;
    for (int k = 0; k < K; ++k) acc += A[row * K + k] * B[k * N + col];
    C[row * N + col] = acc;
  }
}

__global__ void matmul_tiled(const float* A, const float* B, float* C, int M, int N, int K) {
  __shared__ float As[TILE][TILE];
  __shared__ float Bs[TILE][TILE];
  // TODO: recorrer K en pasos de TILE:
  //   cargar As[ty][tx] y Bs[ty][tx] (con bounds check -> 0), __syncthreads(),
  //   acumular As[ty][k]*Bs[k][tx], __syncthreads().
  // Pregunta: ¿cuántas lecturas globales ahorras vs naive? (factor ~TILE)
}

int main() {
  const int M = 1024, N = 1024, K = 1024;
  std::vector<float> A(M * K), B(K * N), C(M * N), ref(M * N, 0.f);
  fill_random(A.data(), M * K); fill_random(B.data(), K * N);
  for (int i = 0; i < M; ++i) for (int k = 0; k < K; ++k) { float a = A[i * K + k];
    for (int j = 0; j < N; ++j) ref[i * N + j] += a * B[k * N + j]; }

  float *dA, *dB, *dC;
  CUDA_CHECK(cudaMalloc(&dA, A.size() * 4)); CUDA_CHECK(cudaMalloc(&dB, B.size() * 4)); CUDA_CHECK(cudaMalloc(&dC, C.size() * 4));
  CUDA_CHECK(cudaMemcpy(dA, A.data(), A.size() * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dB, B.data(), B.size() * 4, cudaMemcpyHostToDevice));
  dim3 block(TILE, TILE), grid((N + TILE - 1) / TILE, (M + TILE - 1) / TILE);

  auto bench = [&](const char* name, void (*k)(const float*, const float*, float*, int, int, int)) {
    CUDA_CHECK(cudaMemset(dC, 0, C.size() * 4));
    k<<<grid, block>>>(dA, dB, dC, M, N, K);
    GpuTimer t; t.start(); k<<<grid, block>>>(dA, dB, dC, M, N, K); float ms = t.stop();
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(C.data(), dC, C.size() * 4, cudaMemcpyDeviceToHost));
    printf("%-6s correct=%d %.3f ms %.1f GFLOP/s\n", name, allclose(C.data(), ref.data(), M * N, 1e-2f, 1e-2f),
           ms, 2.0 * M * N * K / ms / 1e6);
  };
  bench("naive", matmul_naive);
  bench("tiled", matmul_tiled);
  cudaFree(dA); cudaFree(dB); cudaFree(dC);
}
