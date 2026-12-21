// Stateless RNG kernels: uniform and normal (Box-Muller) initialization of Tensor views.
// The random bits for element i are a pure function of (seed, i): no per-thread state,
// no curand, and the result does not depend on the grid or block size.
#include "init.cuh"

namespace {

constexpr int kBlock = 256;

// SplitMix64 finalizer: a bijective 64-bit mixer with good avalanche.
__device__ inline uint64_t mix64(uint64_t z) {
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return z ^ (z >> 31);
}

// 64 random bits for counter i of a seed's stream: output i of SplitMix64
// started from mix64(seed), computed directly instead of by stepping i times.
__device__ inline uint64_t rng_bits(uint64_t seed, uint64_t i) {
  return mix64(mix64(seed) + (i + 1) * 0x9E3779B97F4A7C15ull);
}

// Top 24 bits -> float in [0, 1). Every value k * 2^-24 is exact in FP32.
__device__ inline float to_unit(uint64_t bits) {
  return (float)(bits >> 40) * 0x1p-24f;
}

__global__ void uniform_kernel(Tensor t, uint64_t seed, float lo, float hi, int64_t n) {
  int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float u = to_unit(rng_bits(seed, (uint64_t)i));
  t.data[t.offset_of(i)] = lo + (hi - lo) * u;
}

// One thread per pair (2p, 2p+1): Box-Muller turns two uniforms into two normals.
__global__ void normal_kernel(Tensor t, uint64_t seed, float mean, float std, int64_t n) {
  int64_t p = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  int64_t i = 2 * p;
  if (i >= n) return;
  float u1 = to_unit(rng_bits(seed, (uint64_t)i)) + 0x1p-24f;  // (0, 1]: log(u1) is finite
  float u2 = to_unit(rng_bits(seed, (uint64_t)i + 1));          // [0, 1)
  float r = sqrtf(-2.0f * logf(u1));
  float theta = 6.2831853f * u2;
  t.data[t.offset_of(i)] = mean + std * (r * cosf(theta));
  if (i + 1 < n) t.data[t.offset_of(i + 1)] = mean + std * (r * sinf(theta));
}

unsigned int num_blocks(int64_t threads) {
  int64_t blocks = (threads + kBlock - 1) / kBlock;
  TENSOR_CHECK(blocks <= 0x7fffffff, "tensor too large for a 1D grid");
  return (unsigned int)blocks;
}

}  // namespace

void init_uniform(Tensor t, uint64_t seed, float lo, float hi) {
  TENSOR_CHECK(t.ndim >= 1 && t.data != nullptr, "init_uniform on an empty Tensor");
  TENSOR_CHECK(lo <= hi, "init_uniform needs lo <= hi");
  int64_t n = t.numel();
  uniform_kernel<<<num_blocks(n), kBlock>>>(t, seed, lo, hi, n);
  CUDA_CHECK_LAUNCH();
}

void init_normal(Tensor t, uint64_t seed, float mean, float std) {
  TENSOR_CHECK(t.ndim >= 1 && t.data != nullptr, "init_normal on an empty Tensor");
  TENSOR_CHECK(std >= 0.f, "init_normal needs std >= 0");
  int64_t n = t.numel();
  normal_kernel<<<num_blocks((n + 1) / 2), kBlock>>>(t, seed, mean, std, n);
  CUDA_CHECK_LAUNCH();
}
