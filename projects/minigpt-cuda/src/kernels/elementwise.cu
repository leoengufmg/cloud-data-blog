// Element-wise kernels (add, scale, residual add), each with a scalar and a float4 path.
// Both paths use grid-stride loops: a fixed-size grid, sized from the number of SMs, walks
// any n, so the launch never depends on n fitting a 1D grid.
#include <algorithm>
#include <cstdint>
#include <initializer_list>
#include "common.cuh"
#include "elementwise.cuh"

namespace {

constexpr int kBlock = 256;
// An SM holds 1,024 to 2,048 threads (4 to 8 blocks of 256) on T4 to A100, so 8 blocks per SM
// fill every SM; blocks beyond what fits wait and run in a second wave.
constexpr int kBlocksPerSm = 8;

struct AddOp {
  __device__ float operator()(float a, float b) const { return a + b; }
};

struct ScaleOp {
  float s;
  __device__ float operator()(float x) const { return s * x; }
};

// Thread i handles elements i, i + stride, i + 2 * stride, ... with stride = all threads.
template <typename Op>
__global__ void binary_scalar_kernel(float* out, const float* a, const float* b, int64_t n,
                                     Op op) {
  const int64_t stride = (int64_t)gridDim.x * blockDim.x;
  for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
    out[i] = op(a[i], b[i]);
}

// Same loop over float4 groups: one 16-byte load per input and one 16-byte store per group.
// The last n % 4 elements do not fill a group; threads 0 .. n % 4 - 1 do them one by one.
template <typename Op>
__global__ void binary_vec4_kernel(float* out, const float* a, const float* b, int64_t n,
                                   Op op) {
  const int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const int64_t stride = (int64_t)gridDim.x * blockDim.x;
  const int64_t n4 = n / 4;  // whole float4 groups
  const float4* a4 = reinterpret_cast<const float4*>(a);
  const float4* b4 = reinterpret_cast<const float4*>(b);
  float4* out4 = reinterpret_cast<float4*>(out);
  for (int64_t i = tid; i < n4; i += stride) {
    float4 x = a4[i], y = b4[i];
    out4[i] = make_float4(op(x.x, y.x), op(x.y, y.y), op(x.z, y.z), op(x.w, y.w));
  }
  const int64_t j = n4 * 4 + tid;  // tail: 0 to 3 elements
  if (j < n) out[j] = op(a[j], b[j]);
}

template <typename Op>
__global__ void unary_scalar_kernel(float* out, const float* x, int64_t n, Op op) {
  const int64_t stride = (int64_t)gridDim.x * blockDim.x;
  for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
    out[i] = op(x[i]);
}

template <typename Op>
__global__ void unary_vec4_kernel(float* out, const float* x, int64_t n, Op op) {
  const int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const int64_t stride = (int64_t)gridDim.x * blockDim.x;
  const int64_t n4 = n / 4;
  const float4* x4 = reinterpret_cast<const float4*>(x);
  float4* out4 = reinterpret_cast<float4*>(out);
  for (int64_t i = tid; i < n4; i += stride) {
    float4 v = x4[i];
    out4[i] = make_float4(op(v.x), op(v.y), op(v.z), op(v.w));
  }
  const int64_t j = n4 * 4 + tid;
  if (j < n) out[j] = op(x[j]);
}

// Blocks for `items` work items (floats or float4 groups): one per kBlock items, at least
// one (the tail of a vec4 launch with n < 4 still needs a block), at most kBlocksPerSm per SM.
unsigned int grid_for(int64_t items) {
  int dev = 0, sms = 0;
  CUDA_CHECK(cudaGetDevice(&dev));
  CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
  const int64_t want = (items + kBlock - 1) / kBlock;
  const int64_t cap = (int64_t)std::max(sms, 1) * kBlocksPerSm;
  return (unsigned int)std::max<int64_t>(1, std::min(want, cap));
}

// Exits on a bad size or a null pointer; returns false when there is nothing to do.
bool check_args(int64_t n, std::initializer_list<const void*> ptrs, const char* who) {
  if (n < 0) {
    std::fprintf(stderr, "%s: n must be >= 0\n", who);
    std::exit(EXIT_FAILURE);
  }
  if (n == 0) return false;
  for (const void* p : ptrs) {
    if (!p) {
      std::fprintf(stderr, "%s: pointers must be non-null\n", who);
      std::exit(EXIT_FAILURE);
    }
  }
  return true;
}

// Resolves Auto. Asking for Vec4 with a misaligned pointer is a caller bug: a float4 access
// to an address that is not a multiple of 16 faults on the GPU, so refuse it here.
bool use_vec4(ElementwisePath path, std::initializer_list<const void*> ptrs, const char* who) {
  bool aligned = true;
  for (const void* p : ptrs) aligned = aligned && is_vec4_aligned(p);
  if (path == ElementwisePath::Vec4 && !aligned) {
    std::fprintf(stderr, "%s: the Vec4 path needs 16-byte aligned pointers\n", who);
    std::exit(EXIT_FAILURE);
  }
  return path == ElementwisePath::Vec4 || (path == ElementwisePath::Auto && aligned);
}

template <typename Op>
void launch_binary(float* out, const float* a, const float* b, int64_t n, ElementwisePath path,
                   Op op, const char* who) {
  if (!check_args(n, {out, a, b}, who)) return;
  if (use_vec4(path, {out, a, b}, who))
    binary_vec4_kernel<<<grid_for(n / 4), kBlock>>>(out, a, b, n, op);
  else
    binary_scalar_kernel<<<grid_for(n), kBlock>>>(out, a, b, n, op);
  CUDA_CHECK_LAUNCH();
}

}  // namespace

bool is_vec4_aligned(const void* p) { return reinterpret_cast<uintptr_t>(p) % 16 == 0; }

void elementwise_add(float* out, const float* a, const float* b, int64_t n,
                     ElementwisePath path) {
  launch_binary(out, a, b, n, path, AddOp{}, "elementwise_add");
}

void residual_add(float* x, const float* y, int64_t n, ElementwisePath path) {
  launch_binary(x, x, y, n, path, AddOp{}, "residual_add");
}

void elementwise_scale(float* out, const float* x, float s, int64_t n, ElementwisePath path) {
  if (!check_args(n, {out, x}, "elementwise_scale")) return;
  if (use_vec4(path, {out, x}, "elementwise_scale"))
    unary_vec4_kernel<<<grid_for(n / 4), kBlock>>>(out, x, n, ScaleOp{s});
  else
    unary_scalar_kernel<<<grid_for(n), kBlock>>>(out, x, n, ScaleOp{s});
  CUDA_CHECK_LAUNCH();
}
