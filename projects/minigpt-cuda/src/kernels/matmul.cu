// Matrix multiply forward, two kernels selected by MatmulKernel.
// Naive: one thread computes one output element out[m, n].
// Blocks are 32 x 8 threads. threadIdx.x walks the columns n, so the 32 threads of a warp
// share one row m and take 32 consecutive columns: their reads of b and their writes of out
// are coalesced, and their read of a[m, k] is one address for the whole warp (a broadcast).
// Tiled: still one thread per output, but a 32 x 32 block of threads first copies a 32 x 32
// tile of a and of b into shared memory, then every thread reads its 32 terms from there.
// Each value loaded from global memory is used by 32 threads instead of one.
// RegTiled: each thread computes a 4 x 4 block of out in registers. A 16 x 16 block of threads
// covers 64 x 64 outputs and walks k in steps of 16. Per k step a thread reads 4 values of a and
// 4 of b from shared memory and does 16 multiply-adds: 2 per shared read instead of 0.5.
// Backward (Day 11): da = dout · bᵀ and db = aᵀ · dout reuse the forward kernels on transposed
// copies made by a shared-memory transpose kernel; dbias is a column-sum kernel.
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
static_assert(kTile == kBlockX, "Naive and Tiled cover 32 columns per block: one grid_x for both");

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

// Register-tiled kernel. Block tile 64 x 64 of out, k step 16, 4 x 4 outputs per thread.
constexpr int kRtBM = 64;                   // rows of out per block
constexpr int kRtBN = 64;                   // columns of out per block
constexpr int kRtBK = 16;                   // k per tile step
constexpr int kRtTM = 4;                    // rows of out per thread
constexpr int kRtTN = 4;                    // columns of out per thread
constexpr int kRtTX = kRtBN / kRtTN;        // 16 threads across
constexpr int kRtTY = kRtBM / kRtTM;        // 16 threads down
constexpr int kRtThreads = kRtTX * kRtTY;   // 256
constexpr int kRtAStride = kRtBM + 2;       // a_tile row length: 66, see the bank note below
static_assert(kRtBM * kRtBK == 4 * kRtThreads, "one float4 of a per thread per step");
static_assert(kRtBK * kRtBN == 4 * kRtThreads, "one float4 of b per thread per step");

// Reads x[r, c..c+3] of a rows x cols row-major matrix, with 0 for elements outside it.
// kVec: cols % 4 == 0, c % 4 == 0 and x 16-byte aligned, so the 4 floats are either all inside
// or all outside the matrix and form one aligned float4: a single 16-byte load.
template <bool kVec>
__device__ __forceinline__ float4 load4(const float* x, int64_t r, int64_t c, int64_t rows,
                                        int64_t cols) {
  if constexpr (kVec) {
    if (r < rows && c < cols) return *reinterpret_cast<const float4*>(x + r * cols + c);
    return make_float4(0.f, 0.f, 0.f, 0.f);
  } else {
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = (r < rows && c + i < cols) ? x[r * cols + c + i] : 0.f;
    return make_float4(v[0], v[1], v[2], v[3]);
  }
}

// Thread (tx, ty) owns rows row0 + ty + 16 * i and columns col0 + tx + 16 * j, i, j in 0..3.
// Strided ownership (not 4 adjacent rows and columns) keeps the shared-memory reads of a warp
// on consecutive addresses. Like the tiled kernel: no early return, a uniform k loop, zeros
// outside the matrix, so every thread reaches both __syncthreads of every step.
template <bool kVec>
__global__ void __launch_bounds__(kRtThreads)
    matmul_regtiled_kernel(float* out, const float* a, const float* b, const float* bias, int M,
                           int K, int N) {
  // a_tile is stored transposed: a_tile[k][i] = a[row0 + i, k0 + k], so the 4 values of a a
  // thread needs for one k sit in one row of a_tile, like the 4 values of b in b_tile.
  // Bank note (bank = float index % 32; a warp is two values of ty and 16 of tx):
  //   a_tile store [c4 + q][r] (r = 0..7, c4 = 0, 4, 8, 12): bank = (2 * (c4 + q) + r) % 32,
  //     32 distinct banks thanks to the row length 66. With 64 it would be r: 4-way conflict.
  //   a_tile read [k][ty + 16i]: two addresses (two ty), adjacent banks; else broadcast.
  //   b_tile read [k][tx + 16j]: 16 consecutive floats, each shared by the two ty: broadcast.
  //   b_tile store: one float4 per thread, the warp covers 512 contiguous bytes: no conflict.
  __shared__ float a_tile[kRtBK][kRtAStride];
  __shared__ __align__(16) float b_tile[kRtBK][kRtBN];  // b_tile[k][j] = b[k0 + k, col0 + j]
  const int tx = threadIdx.x, ty = threadIdx.y;
  const int tid = ty * kRtTX + tx;
  const int64_t row0 = (int64_t)blockIdx.y * kRtBM, col0 = (int64_t)blockIdx.x * kRtBN;
  // Loader roles. a: 64 rows x 4 chunks of 4 k; a warp reads 8 rows x 64 contiguous bytes.
  // b: 16 rows x 16 chunks of 4 columns; a warp reads 2 rows x 256 contiguous bytes.
  const int a_r = tid / 4, a_c = (tid % 4) * 4;
  const int b_r = tid / 16, b_c = (tid % 16) * 4;

  float acc[kRtTM][kRtTN] = {};
  for (int64_t k0 = 0; k0 < K; k0 += kRtBK) {
    const float4 av = load4<kVec>(a, row0 + a_r, k0 + a_c, M, K);
    const float4 bv = load4<kVec>(b, k0 + b_r, col0 + b_c, K, N);
    a_tile[a_c + 0][a_r] = av.x;
    a_tile[a_c + 1][a_r] = av.y;
    a_tile[a_c + 2][a_r] = av.z;
    a_tile[a_c + 3][a_r] = av.w;
    *reinterpret_cast<float4*>(&b_tile[b_r][b_c]) = bv;
    __syncthreads();  // both tiles complete before anyone reads them
#pragma unroll
    for (int k = 0; k < kRtBK; ++k) {
      float af[kRtTM], bf[kRtTN];  // 8 shared-memory reads feed 16 multiply-adds
#pragma unroll
      for (int i = 0; i < kRtTM; ++i) af[i] = a_tile[k][ty + i * kRtTY];
#pragma unroll
      for (int j = 0; j < kRtTN; ++j) bf[j] = b_tile[k][tx + j * kRtTX];
#pragma unroll
      for (int i = 0; i < kRtTM; ++i)
#pragma unroll
        for (int j = 0; j < kRtTN; ++j) acc[i][j] += af[i] * bf[j];
    }
    __syncthreads();  // everyone done reading before the next step overwrites the tiles
  }
#pragma unroll
  for (int i = 0; i < kRtTM; ++i) {
    const int64_t m = row0 + ty + i * kRtTY;
#pragma unroll
    for (int j = 0; j < kRtTN; ++j) {
      const int64_t n = col0 + tx + j * kRtTX;
      if (m < M && n < N) out[m * N + n] = bias ? acc[i][j] + bias[n] : acc[i][j];
    }
  }
}

// ---- Backward pass helpers (Day 11) ----

constexpr int kTrTile = 32;  // transpose: 32 x 32 tile per block
constexpr int kTrRows = 8;   // 32 x 8 threads, each moves 4 elements of the tile

// out (cols, rows) = in (rows, cols)ᵀ. Block (bx, by) moves the tile at rows by*32..,
// columns bx*32.. of in. Read phase: a warp is one row of the tile, 32 consecutive columns of
// in: coalesced. Write phase: a warp writes 32 consecutive columns of out (= rows of in):
// coalesced too. The transpose itself happens in shared memory, between the two phases.
__global__ void __launch_bounds__(kTrTile * kTrRows)
    transpose_kernel(float* out, const float* in, int rows, int cols) {
  // Row length 33, not 32: the write phase reads a column, tile[tx][i], whose bank would be
  // (32 * tx + i) % 32 = i for every thread of the warp (32-way conflict). With 33 it is
  // (33 * tx + i) % 32 = (tx + i) % 32: 32 distinct banks.
  __shared__ float tile[kTrTile][kTrTile + 1];
  const int tx = threadIdx.x, ty = threadIdx.y;
  const int64_t r0 = (int64_t)blockIdx.y * kTrTile, c0 = (int64_t)blockIdx.x * kTrTile;
  for (int i = ty; i < kTrTile; i += kTrRows) {
    const int64_t r = r0 + i, c = c0 + tx;
    if (r < rows && c < cols) tile[i][tx] = in[r * cols + c];
  }
  __syncthreads();  // reached by every thread: the bounds checks only guard memory accesses
  for (int i = ty; i < kTrTile; i += kTrRows) {
    const int64_t r = r0 + tx, c = c0 + i;  // out[c, r] = in[r, c] = tile[tx][i]
    if (r < rows && c < cols) out[c * rows + r] = tile[tx][i];
  }
}

constexpr int kBiasX = 32;  // bias gradient: 32 columns per block, one warp across them
constexpr int kBiasY = 8;   // 8 rows of threads split the M rows, then combine

// dbias[n] = sum over m of dout[m, n]. Thread (tx, ty) sums rows ty, ty + 8, ty + 16, ... of
// column n in FP32; the 8 partial sums of a column are then added by thread ty == 0. A warp
// (one ty) reads 32 consecutive floats of one row: coalesced. Deterministic: no atomics, the
// order of additions is fixed for given M and N.
__global__ void __launch_bounds__(kBiasX * kBiasY)
    bias_backward_kernel(float* dbias, const float* dout, int M, int N) {
  __shared__ float partial[kBiasY][kBiasX];
  const int tx = threadIdx.x, ty = threadIdx.y;
  const int64_t n = (int64_t)blockIdx.x * kBiasX + tx;
  float acc = 0.f;
  if (n < N)
    for (int64_t m = ty; m < M; m += kBiasY) acc += dout[m * N + n];
  partial[ty][tx] = acc;
  __syncthreads();  // outside the n < N branch: every thread of the block reaches it
  if (ty == 0 && n < N) {
    float sum = 0.f;
    for (int i = 0; i < kBiasY; ++i) sum += partial[i][tx];
    dbias[n] = sum;
  }
}

}  // namespace

bool matmul_regtiled_vector_loads(const float* a, const float* b, int K, int N) {
  return K % 4 == 0 && N % 4 == 0 && reinterpret_cast<uintptr_t>(a) % 16 == 0 &&
         reinterpret_cast<uintptr_t>(b) % 16 == 0;
}

void matmul_forward(float* out, const float* a, const float* b, const float* bias, int M, int K,
                    int N, MatmulKernel kernel) {
  if (kernel != MatmulKernel::Naive && kernel != MatmulKernel::Tiled &&
      kernel != MatmulKernel::RegTiled) {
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
  const int rows_per_block = kernel == MatmulKernel::RegTiled ? kRtBM
                             : kernel == MatmulKernel::Tiled  ? kTile
                                                              : kBlockY;
  const int cols_per_block = kernel == MatmulKernel::RegTiled ? kRtBN : kBlockX;  // kTile == kBlockX
  // 64-bit ceil-div: N + 31 would overflow an int for N close to INT_MAX.
  const int64_t grid_x = ((int64_t)N + cols_per_block - 1) / cols_per_block;
  const int64_t grid_y = ((int64_t)M + rows_per_block - 1) / rows_per_block;
  if (grid_y > kMaxGridY) {
    std::fprintf(stderr, "matmul_forward: M = %d is too large for the grid (max %d)\n", M,
                 kMaxGridY * rows_per_block);
    std::exit(EXIT_FAILURE);
  }
  const dim3 grid((unsigned int)grid_x, (unsigned int)grid_y);
  if (kernel == MatmulKernel::RegTiled) {
    const dim3 block(kRtTX, kRtTY);
    if (matmul_regtiled_vector_loads(a, b, K, N))
      matmul_regtiled_kernel<true><<<grid, block>>>(out, a, b, bias, M, K, N);
    else
      matmul_regtiled_kernel<false><<<grid, block>>>(out, a, b, bias, M, K, N);
  } else if (kernel == MatmulKernel::Tiled)
    matmul_tiled_kernel<<<grid, dim3(kTile, kTile)>>>(out, a, b, bias, M, K, N);
  else
    matmul_naive_kernel<<<grid, dim3(kBlockX, kBlockY)>>>(out, a, b, bias, M, K, N);
  CUDA_CHECK_LAUNCH();
}

static void matmul_fail(const char* msg) {
  std::fprintf(stderr, "%s\n", msg);
  std::exit(EXIT_FAILURE);
}

void matmul_transpose(float* out, const float* in, int rows, int cols) {
  if (rows < 0 || cols < 0) matmul_fail("matmul_transpose: sizes must be >= 0");
  if (rows == 0 || cols == 0) return;
  if (!out || !in) matmul_fail("matmul_transpose: out and in must be non-null");
  const int64_t grid_x = ((int64_t)cols + kTrTile - 1) / kTrTile;
  const int64_t grid_y = ((int64_t)rows + kTrTile - 1) / kTrTile;
  if (grid_y > kMaxGridY) matmul_fail("matmul_transpose: too many rows for the grid");
  transpose_kernel<<<dim3((unsigned int)grid_x, (unsigned int)grid_y), dim3(kTrTile, kTrRows)>>>(
      out, in, rows, cols);
  CUDA_CHECK_LAUNCH();
}

void matmul_bias_backward(float* dbias, const float* dout, int M, int N) {
  if (M < 0 || N < 0) matmul_fail("matmul_bias_backward: sizes must be >= 0");
  if (N == 0) return;
  if (!dbias || (M > 0 && !dout))
    matmul_fail("matmul_bias_backward: dbias and dout must be non-null");
  const int64_t grid_x = ((int64_t)N + kBiasX - 1) / kBiasX;
  bias_backward_kernel<<<(unsigned int)grid_x, dim3(kBiasX, kBiasY)>>>(dbias, dout, M, N);
  CUDA_CHECK_LAUNCH();
}

size_t matmul_backward_scratch_floats(int M, int K, int N) {
  if (M < 0 || K < 0 || N < 0) matmul_fail("matmul_backward_scratch_floats: sizes must be >= 0");
  const size_t bt = (size_t)K * N, at = (size_t)M * K;
  return bt > at ? bt : at;
}

void matmul_backward(float* da, float* db, float* dbias, const float* dout, const float* a,
                     const float* b, int M, int K, int N, float* scratch, MatmulKernel kernel) {
  if (kernel != MatmulKernel::Naive && kernel != MatmulKernel::Tiled &&
      kernel != MatmulKernel::RegTiled)
    matmul_fail("matmul_backward: unknown MatmulKernel");
  if (M < 0 || K < 0 || N < 0) matmul_fail("matmul_backward: sizes must be >= 0");
  const bool want_da = da && M > 0 && K > 0;  // da has M * K elements
  const bool want_db = db && K > 0 && N > 0;  // db has K * N elements
  // Inputs each gradient reads. An empty sum (N == 0 for da, M == 0 for db) reads nothing.
  if (((want_da && N > 0) || (want_db && M > 0) || (dbias && M > 0 && N > 0)) && !dout)
    matmul_fail("matmul_backward: dout must be non-null");
  if (want_da && N > 0 && (!b || !scratch))
    matmul_fail("matmul_backward: da needs b and scratch");
  if (want_db && M > 0 && (!a || !scratch))
    matmul_fail("matmul_backward: db needs a and scratch");
  // Everything below runs on the default stream, in order, so scratch can be reused: the
  // transpose of a cannot start before the da matmul has finished reading bᵀ.
  if (want_da) {
    matmul_transpose(scratch, b, K, N);                            // scratch = bᵀ (N, K)
    matmul_forward(da, dout, scratch, nullptr, M, N, K, kernel);  // (M, N) · (N, K)
  }
  if (want_db) {
    matmul_transpose(scratch, a, M, K);                            // scratch = aᵀ (K, M)
    matmul_forward(db, scratch, dout, nullptr, K, M, N, kernel);  // (K, M) · (M, N)
  }
  if (dbias) matmul_bias_backward(dbias, dout, M, N);
}
