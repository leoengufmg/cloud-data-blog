// Matrix multiply forward, two kernels selected by MatmulKernel.
// Naive: one thread computes one output element out[m, n].
// Blocks are 32 x 8 threads. threadIdx.x walks the columns n, so the 32 threads of a warp
// share one row m and take 32 consecutive columns: their reads of b and their writes of out
// are coalesced, and their read of a[m, k] is one address for the whole warp (a broadcast).
// Tiled: still one thread per output, but a 32 x 32 block of threads first copies a 32 x 32
// tile of a and of b into shared memory, then every thread reads its 32 terms from there.
// Each value loaded from global memory is used by 32 threads instead of one.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include "common.cuh"
#include "matmul.cuh"

namespace {

constexpr int kBlockX = 32;  // columns per block: one warp across a row
constexpr int kBlockY = 8;   // rows per block: 256 threads in total
constexpr int kMaxGridY = 65535;
constexpr int kTile = 32;    // tiled kernel: 32 x 32 outputs per block, 32 x 32 threads
static_assert(kTile == kBlockX, "both kernels cover 32 columns per block: one grid_x for both");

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

// Block (bx, by) computes the 32 x 32 tile of out at rows by*32.., columns bx*32..
// It walks k in steps of 32: load a[rows, k0..k0+31] and b[k0..k0+31, cols] into shared
// memory, synchronize, accumulate 32 terms per thread from shared memory, synchronize again.
// Threads outside the matrix still load (zeros) and reach every __syncthreads.
__global__ void __launch_bounds__(kTile * kTile)
    matmul_tiled_kernel(float* out, const float* a, const float* b, const float* bias, int M,
                        int K, int N) {
  // A warp is one row ty of the block (32 consecutive tx). Bank of a float = its index % 32.
  // Stores [ty][tx] and reads b_tile[k][tx] hit 32 different banks; reads a_tile[ty][k] are
  // one address for the whole warp (a broadcast). No bank conflicts, so no padding column.
  __shared__ float a_tile[kTile][kTile];  // a_tile[i][j] = a[row0 + i, k0 + j]
  __shared__ float b_tile[kTile][kTile];  // b_tile[i][j] = b[k0 + i, col0 + j]
  const int tx = threadIdx.x, ty = threadIdx.y;
  const int64_t m = (int64_t)blockIdx.y * kTile + ty;  // row of out
  const int64_t n = (int64_t)blockIdx.x * kTile + tx;  // column of out
  float acc = 0.f;
  for (int64_t k0 = 0; k0 < K; k0 += kTile) {
    // One element of each tile per thread; consecutive tx read consecutive addresses.
    // Outside the matrix the thread stores 0. Where k0 + k >= K both tiles hold 0, so for
    // every valid output the padded terms are 0 * 0: an exact zero, no rounding.
    const int64_t ka = k0 + tx, kb = k0 + ty;
    a_tile[ty][tx] = (m < M && ka < K) ? a[m * K + ka] : 0.f;
    b_tile[ty][tx] = (kb < K && n < N) ? b[kb * N + n] : 0.f;
    __syncthreads();  // both tiles complete before anyone reads them
    for (int k = 0; k < kTile; ++k) acc += a_tile[ty][k] * b_tile[k][tx];
    __syncthreads();  // everyone done reading before the next step overwrites the tiles
  }
  if (m < M && n < N) {  // edge tiles when M or N is not a multiple of 32
    if (bias) acc += bias[n];
    out[m * N + n] = acc;
  }
}

}  // namespace

void matmul_forward(float* out, const float* a, const float* b, const float* bias, int M, int K,
                    int N, MatmulKernel kernel) {
  if (kernel != MatmulKernel::Naive && kernel != MatmulKernel::Tiled) {
    std::fprintf(stderr, "matmul_forward: unknown MatmulKernel\n");
    std::exit(EXIT_FAILURE);
  }
  if (M < 0 || K < 0 || N < 0) {
    std::fprintf(stderr, "matmul_forward: sizes must be >= 0\n");
    std::exit(EXIT_FAILURE);
  }
  if (M == 0 || N == 0) return;
  if (!out || (K > 0 && (!a || !b))) {
    std::fprintf(stderr, "matmul_forward: out, a and b must be non-null\n");
    std::exit(EXIT_FAILURE);
  }
  // Rows of out per block: grid.y is at most 65,535, so this sets the largest M.
  const int rows_per_block = kernel == MatmulKernel::Tiled ? kTile : kBlockY;
  // 64-bit ceil-div: N + 31 would overflow an int for N close to INT_MAX.
  const int64_t grid_x = ((int64_t)N + kBlockX - 1) / kBlockX;  // kTile == kBlockX
  const int64_t grid_y = ((int64_t)M + rows_per_block - 1) / rows_per_block;
  if (grid_y > kMaxGridY) {
    std::fprintf(stderr, "matmul_forward: M = %d is too large for the grid (max %d)\n", M,
                 kMaxGridY * rows_per_block);
    std::exit(EXIT_FAILURE);
  }
  const dim3 grid((unsigned int)grid_x, (unsigned int)grid_y);
  if (kernel == MatmulKernel::Tiled)
    matmul_tiled_kernel<<<grid, dim3(kTile, kTile)>>>(out, a, b, bias, M, K, N);
  else
    matmul_naive_kernel<<<grid, dim3(kBlockX, kBlockY)>>>(out, a, b, bias, M, K, N);
  CUDA_CHECK_LAUNCH();
}
