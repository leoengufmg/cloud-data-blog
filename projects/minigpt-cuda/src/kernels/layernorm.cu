// LayerNorm forward: one warp per row, warp-shuffle reductions for the mean and the variance.
// A block has 8 warps; warps walk the rows with a grid-stride loop, so any N works with a grid
// sized from the SM count. Lane l handles columns l, l + 32, l + 64, ... of its row, so the 32
// lanes read 32 consecutive floats per step (coalesced) and any C works, including C < 32.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include "common.cuh"
#include "layernorm.cuh"

namespace {

constexpr int kWarpSize = 32;
constexpr int kWarpsPerBlock = 8;
constexpr int kBlock = kWarpSize * kWarpsPerBlock;  // 256 threads
constexpr int kBlocksPerSm = 8;  // as in elementwise.cu: enough blocks to fill every SM

// Butterfly sum over the 32 lanes of a warp: after 5 steps every lane holds the total.
// All 32 lanes must call it together (full mask); the caller keeps whole warps active.
__device__ __forceinline__ float warp_sum(float v) {
  for (int offset = kWarpSize / 2; offset > 0; offset /= 2) {
    v += __shfl_xor_sync(0xffffffffu, v, offset);
  }
  return v;
}

__global__ void layernorm_forward_kernel(float* out, float* mean, float* rstd, const float* x,
                                         const float* weight, const float* bias, int64_t N,
                                         int C, float eps) {
  const int lane = threadIdx.x % kWarpSize;
  const int64_t warps = (int64_t)gridDim.x * kWarpsPerBlock;
  // row is the same for all lanes of a warp, so a warp enters and leaves the loop as a whole
  // and the shuffles always see 32 active lanes.
  for (int64_t row = (int64_t)blockIdx.x * kWarpsPerBlock + threadIdx.x / kWarpSize; row < N;
       row += warps) {
    const float* xr = x + row * C;
    float* yr = out + row * C;

    // Pass 1: mean. Each lane sums its columns, then the warp adds the 32 partial sums.
    float sum = 0.f;
    for (int c = lane; c < C; c += kWarpSize) sum += xr[c];
    const float m = warp_sum(sum) / C;

    // Pass 2: variance around the mean (no E[x^2] - E[x]^2 cancellation).
    float sq = 0.f;
    for (int c = lane; c < C; c += kWarpSize) {
      const float d = xr[c] - m;
      sq += d * d;
    }
    const float s = 1.f / sqrtf(warp_sum(sq) / C + eps);

    // Pass 3: normalize, scale and shift. Each lane writes only the columns it read, so
    // out == x is safe.
    for (int c = lane; c < C; c += kWarpSize) {
      yr[c] = (xr[c] - m) * s * weight[c] + bias[c];
    }
    if (lane == 0) {  // saved for the backward pass
      if (mean) mean[row] = m;
      if (rstd) rstd[row] = s;
    }
  }
}

unsigned int grid_for_rows(int64_t rows) {
  int dev = 0, sms = 0;
  CUDA_CHECK(cudaGetDevice(&dev));
  CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
  const int64_t want = (rows + kWarpsPerBlock - 1) / kWarpsPerBlock;
  const int64_t cap = (int64_t)std::max(sms, 1) * kBlocksPerSm;
  return (unsigned int)std::max<int64_t>(1, std::min(want, cap));
}

void fail(const char* msg) {
  std::fprintf(stderr, "layernorm_forward: %s\n", msg);
  std::exit(EXIT_FAILURE);
}

}  // namespace

void layernorm_forward(float* out, float* mean, float* rstd, const float* x,
                       const float* weight, const float* bias, int64_t N, int C, float eps) {
  if (N < 0) fail("N must be >= 0");
  if (C < 1) fail("C must be >= 1");
  if (!(eps >= 0.f) || std::isinf(eps)) fail("eps must be finite and >= 0");
  if (N == 0) return;
  if (N > INT64_MAX / C) fail("N * C overflows int64");
  if (!out || !x || !weight || !bias) fail("out, x, weight and bias must be non-null");
  layernorm_forward_kernel<<<grid_for_rows(N), kBlock>>>(out, mean, rstd, x, weight, bias, N,
                                                         C, eps);
  CUDA_CHECK_LAUNCH();
}
