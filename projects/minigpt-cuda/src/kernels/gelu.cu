// GELU forward and backward (tanh approximation), plain and with a fused bias.
// Grid-stride loops over the flat index, on a grid sized from the SM count, as in
// elementwise.cu. With a bias, element i belongs to column i % cols.
#include <algorithm>
#include <cfloat>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include "common.cuh"
#include "gelu.cuh"

namespace {

constexpr int kBlock = 256;
constexpr int kBlocksPerSm = 8;  // same reasoning as elementwise.cu: fills every SM

constexpr float kSqrt2OverPi = 0.7978845608f;  // sqrt(2 / pi)
constexpr float kCubic = 0.044715f;

// gelu(x) = x * s and gelu'(x) = s + 2 * x * u' * s * (1 - s), with s = 1 / (1 + e) and
// e = exp(-2u). 1 - s = e * s, so s * (1 - s) = e * s * s needs no subtraction.
__device__ __forceinline__ float gelu_value(float x) {
  const float u = kSqrt2OverPi * x * (1.f + kCubic * x * x);
  const float s = 1.f / (1.f + expf(-2.f * u));  // e = inf -> s = 0; e = 0 -> s = 1
  return s == 0.f ? 0.f : x * s;  // -inf gives 0, not -inf * 0; NaN stays NaN
}

__device__ __forceinline__ float gelu_grad(float x) {
  const float x2 = x * x;
  const float u = kSqrt2OverPi * x * (1.f + kCubic * x2);
  const float du = kSqrt2OverPi * (1.f + 3.f * kCubic * x2);  // u'(x)
  const float e = expf(-2.f * u);
  const float s = 1.f / (1.f + e);
  // e is 0 or inf only when |x| > 10. The second term is then below 1e-30, but x * du can
  // overflow to inf and inf * 0 is NaN, so the term is set to 0 without computing it.
  // Where e is finite and nonzero, |x * du| stays below about 145: nothing overflows.
  const bool finite_e = e > 0.f && e <= FLT_MAX;
  const float t = finite_e ? 2.f * x * du * (e * s * s) : 0.f;  // e * s * s = s * (1 - s)
  return s + t;
}

template <bool kBias>
__global__ void gelu_forward_kernel(float* out, const float* x, const float* bias, int64_t n,
                                    int64_t cols) {
  const int64_t stride = (int64_t)gridDim.x * blockDim.x;
  for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
    const float v = kBias ? x[i] + bias[i % cols] : x[i];
    out[i] = gelu_value(v);
  }
}

template <bool kBias>
__global__ void gelu_backward_kernel(float* dx, const float* x, const float* bias,
                                     const float* dout, int64_t n, int64_t cols) {
  const int64_t stride = (int64_t)gridDim.x * blockDim.x;
  for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
    const float v = kBias ? x[i] + bias[i % cols] : x[i];
    dx[i] = gelu_grad(v) * dout[i];  // both inputs read before dx[i] is written
  }
}

unsigned int grid_for(int64_t items) {
  int dev = 0, sms = 0;
  CUDA_CHECK(cudaGetDevice(&dev));
  CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
  const int64_t want = (items + kBlock - 1) / kBlock;
  const int64_t cap = (int64_t)std::max(sms, 1) * kBlocksPerSm;
  return (unsigned int)std::max<int64_t>(1, std::min(want, cap));
}

// Exits on a negative size, an overflowing rows * cols or a null pointer; returns the element
// count, 0 when there is nothing to do (pointers are not used then and may be null).
int64_t check_args(int64_t rows, int64_t cols, std::initializer_list<const void*> ptrs,
                   const char* who) {
  if (rows < 0 || cols < 0) {
    std::fprintf(stderr, "%s: sizes must be >= 0\n", who);
    std::exit(EXIT_FAILURE);
  }
  if (rows == 0 || cols == 0) return 0;
  if (rows > INT64_MAX / cols) {
    std::fprintf(stderr, "%s: rows * cols overflows int64\n", who);
    std::exit(EXIT_FAILURE);
  }
  for (const void* p : ptrs) {
    if (!p) {
      std::fprintf(stderr, "%s: pointers must be non-null\n", who);
      std::exit(EXIT_FAILURE);
    }
  }
  return rows * cols;
}

}  // namespace

void gelu_forward(float* out, const float* x, int64_t n) {
  const int64_t total = check_args(1, n, {out, x}, "gelu_forward");
  if (total == 0) return;
  gelu_forward_kernel<false><<<grid_for(total), kBlock>>>(out, x, nullptr, total, total);
  CUDA_CHECK_LAUNCH();
}

void gelu_backward(float* dx, const float* x, const float* dout, int64_t n) {
  const int64_t total = check_args(1, n, {dx, x, dout}, "gelu_backward");
  if (total == 0) return;
  gelu_backward_kernel<false><<<grid_for(total), kBlock>>>(dx, x, nullptr, dout, total, total);
  CUDA_CHECK_LAUNCH();
}

void gelu_bias_forward(float* out, const float* x, const float* bias, int64_t rows,
                       int64_t cols) {
  const int64_t total = check_args(rows, cols, {out, x, bias}, "gelu_bias_forward");
  if (total == 0) return;
  gelu_forward_kernel<true><<<grid_for(total), kBlock>>>(out, x, bias, total, cols);
  CUDA_CHECK_LAUNCH();
}

void gelu_bias_backward(float* dx, const float* x, const float* bias, const float* dout,
                        int64_t rows, int64_t cols) {
  const int64_t total = check_args(rows, cols, {dx, x, bias, dout}, "gelu_bias_backward");
  if (total == 0) return;
  gelu_backward_kernel<true><<<grid_for(total), kBlock>>>(dx, x, bias, dout, total, cols);
  CUDA_CHECK_LAUNCH();
}
