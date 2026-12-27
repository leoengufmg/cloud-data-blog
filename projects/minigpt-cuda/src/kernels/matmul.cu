// Naive matrix multiply: one thread computes one output element out[m, n].
// Blocks are 32 x 8 threads. threadIdx.x walks the columns n, so the 32 threads of a warp
// share one row m and take 32 consecutive columns: their reads of b and their writes of out
// are coalesced, and their read of a[m, k] is one address for the whole warp (a broadcast).
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include "common.cuh"
#include "matmul.cuh"

namespace {

constexpr int kBlockX = 32;  // columns per block: one warp across a row
constexpr int kBlockY = 8;   // rows per block: 256 threads in total
constexpr int kMaxGridY = 65535;

__global__ void matmul_naive_kernel(float* out, const float* a, const float* b,
                                    const float* bias, int M, int K, int N) {
  const int64_t n = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;  // column of out
  const int64_t m = (int64_t)blockIdx.y * blockDim.y + threadIdx.y;  // row of out
  if (m >= M || n >= N) return;  // edge blocks when M or N is not a multiple of the block
  const float* a_row = a + m * K;  // a[m, 0]
  float acc = 0.f;
  for (int k = 0; k < K; ++k) acc += a_row[k] * b[(int64_t)k * N + n];  // 2 FLOPs per k
  if (bias) acc += bias[n];
  out[m * N + n] = acc;
}

}  // namespace

void matmul_forward(float* out, const float* a, const float* b, const float* bias, int M, int K,
                    int N) {
  if (M < 0 || K < 0 || N < 0) {
    std::fprintf(stderr, "matmul_forward: sizes must be >= 0\n");
    std::exit(EXIT_FAILURE);
  }
  if (M == 0 || N == 0) return;
  if (!out || (K > 0 && (!a || !b))) {
    std::fprintf(stderr, "matmul_forward: out, a and b must be non-null\n");
    std::exit(EXIT_FAILURE);
  }
  const dim3 block(kBlockX, kBlockY);
  // 64-bit ceil-div: N + 31 would overflow an int for N close to INT_MAX.
  const int64_t grid_x = ((int64_t)N + kBlockX - 1) / kBlockX;
  const int64_t grid_y = ((int64_t)M + kBlockY - 1) / kBlockY;
  if (grid_y > kMaxGridY) {
    std::fprintf(stderr, "matmul_forward: M = %d is too large for the grid (max %d)\n", M,
                 kMaxGridY * kBlockY);
    std::exit(EXIT_FAILURE);
  }
  const dim3 grid((unsigned int)grid_x, (unsigned int)grid_y);
  matmul_naive_kernel<<<grid, block>>>(out, a, b, bias, M, K, N);
  CUDA_CHECK_LAUNCH();
}
