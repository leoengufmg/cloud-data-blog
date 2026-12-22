// Smoke benchmark for the harness: three tiny kernels with known costs.
//   copy      y = x                    memory-bound, reports GB/s
//   saxpy     z = a * x + y            memory-bound, 2 FLOPs per 12 bytes
//   fma_chain y = 256 dependent FMAs   compute-bound, reports GFLOP/s
// Each kernel is checked against a CPU reference first: timing a wrong kernel is useless.
#include <cmath>
#include <vector>
#include "bench.hpp"
#include "common.cuh"
#include "testing.hpp"

constexpr int kBlock = 256;
constexpr int kChain = 256;  // FMAs per element in fma_chain

__global__ void copy_kernel(const float* x, float* y, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = x[i];
}

__global__ void saxpy_kernel(float a, const float* x, const float* y, float* z, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) z[i] = a * x[i] + y[i];
}

// v = v * a + b, kChain times. Explicit fmaf: one rounding per step, same as std::fma.
__global__ void fma_chain_kernel(const float* x, float* y, float a, float b, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float v = x[i];
  for (int k = 0; k < kChain; ++k) v = fmaf(v, a, b);
  y[i] = v;
}

static std::vector<float> download(const DeviceBuffer<float>& buf) {
  std::vector<float> v(buf.size());
  buf.download(v.data());
  return v;
}

int main() {
  const int n = (1 << 24) + 7;  // 16.8M floats = 64 MiB per buffer, 128+ MiB per kernel:
                                // larger than L2, and not a multiple of the block size
  const float a = 1.7f, fa = 0.99f, fb = 0.01f;
  const unsigned grid = ceil_div(n, kBlock);

  int dev = 0;
  cudaDeviceProp prop;
  CUDA_CHECK(cudaGetDevice(&dev));
  CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
  std::printf("device: %s (sm_%d%d), theoretical peak bandwidth ~%.0f GB/s\n", prop.name,
              prop.major, prop.minor, peak_bandwidth_gbs(dev));

  auto x = random_vector(n, 1), y = random_vector(n, 2);
  DeviceBuffer<float> dx(n), dy(n), dz(n);
  dx.upload(x.data());
  dy.upload(y.data());

  // 1. Correctness first, against simple CPU loops.
  bool ok = true;
  std::vector<float> want(n);

  copy_kernel<<<grid, kBlock>>>(dx.data(), dz.data(), n);
  CUDA_CHECK_LAUNCH();
  ok &= all_close(download(dz), x, 0.f, 0.f, "check/copy");  // a copy must be exact

  // The GPU may fuse a * x + y into one FMA (one rounding) while the CPU rounds twice.
  // |a*x + y| <= 2.7 here, where one FP32 ulp is 2.4e-7, so 1e-6 covers that difference.
  saxpy_kernel<<<grid, kBlock>>>(a, dx.data(), dy.data(), dz.data(), n);
  CUDA_CHECK_LAUNCH();
  for (int i = 0; i < n; ++i) want[i] = a * x[i] + y[i];
  ok &= all_close(download(dz), want, 1e-6f, 1e-6f, "check/saxpy");

  // fmaf on the GPU and std::fma on the CPU are both correctly rounded, so the same
  // sequence of 256 FMAs gives bit-identical results: tolerance 0. The CPU loop costs
  // 256 FMAs per element, so it checks every 97th element plus the last 300 (which cover
  // the partial last block) instead of all 16.8M.
  fma_chain_kernel<<<grid, kBlock>>>(dx.data(), dz.data(), fa, fb, n);
  CUDA_CHECK_LAUNCH();
  auto all = download(dz);
  std::vector<int> idx;
  for (int i = 0; i < n; i += 97) idx.push_back(i);
  for (int i = n - 300; i < n; ++i) idx.push_back(i);
  std::vector<float> got_s, want_s;
  for (int i : idx) {
    float v = x[i];
    for (int k = 0; k < kChain; ++k) v = std::fma(v, fa, fb);
    got_s.push_back(all[i]);
    want_s.push_back(v);
  }
  ok &= all_close(got_s, want_s, 0.f, 0.f, "check/fma_chain");
  if (!ok) {
    std::printf("CHECKS FAILED: not timing wrong kernels\n");
    return 1;
  }

  // 2. Timing: bytes and FLOPs are the minimum the kernel must move and compute.
  const double fbytes = 4.0 * n;  // bytes per float array
  print_bench_header();
  auto r = bench_median([&] {
    copy_kernel<<<grid, kBlock>>>(dx.data(), dz.data(), n);
    CUDA_CHECK_LAUNCH();
  });
  print_bench("copy", r, 2 * fbytes, 0);

  r = bench_median([&] {
    saxpy_kernel<<<grid, kBlock>>>(a, dx.data(), dy.data(), dz.data(), n);
    CUDA_CHECK_LAUNCH();
  });
  print_bench("saxpy", r, 3 * fbytes, 2.0 * n);

  r = bench_median([&] {
    fma_chain_kernel<<<grid, kBlock>>>(dx.data(), dz.data(), fa, fb, n);
    CUDA_CHECK_LAUNCH();
  });
  print_bench("fma_chain", r, 2 * fbytes, 2.0 * kChain * n);
  return 0;
}
