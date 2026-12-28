// Naive vs tiled matmul at the four linear-layer shapes of a GPT-2 small block, for a batch of
// B = 8 sequences of T = 1024 tokens (M = 8,192 rows), all with a bias:
//   qkv        (M, 768)  · (768, 2304)   attention input projection
//   attn proj  (M, 768)  · (768, 768)    attention output projection
//   mlp fc     (M, 768)  · (768, 3072)   MLP expansion
//   mlp proj   (M, 3072) · (3072, 768)   MLP contraction
// FLOPs = 2 * M * K * N for both kernels (the M * N bias adds are left out, under 0.07%).
// Both kernels are checked on the same 8 whole rows of out before anything is timed, with the
// gamma(K + 2) * s bound of tests/test_matmul_tiled.cu. The last column is the naive median
// time divided by the tiled median time: above 1 means the tiled kernel is faster.
#include <cmath>
#include <cstdio>
#include <vector>
#include "bench.hpp"
#include "common.cuh"
#include "kernels/matmul.cuh"
#include "matmul_ref.hpp"
#include "testing.hpp"

struct Shape {
  const char* name;
  int K, N;
};

struct Case {
  Shape shape;
  DeviceBuffer<float> a, b, bias, out;
};

int main() {
  const int M = 8 * 1024;
  const Shape shapes[] = {{"qkv", 768, 2304}, {"attn proj", 768, 768}, {"mlp fc", 768, 3072},
                          {"mlp proj", 3072, 768}};
  const MatmulKernel kernels[] = {MatmulKernel::Naive, MatmulKernel::Tiled};
  const char* kernel_names[] = {"naive", "tiled"};

  int dev = 0;
  cudaDeviceProp prop;
  CUDA_CHECK(cudaGetDevice(&dev));
  CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
  std::printf("device: %s (sm_%d%d), %d SMs; compare GFLOP/s with its FP32 peak (datasheet)\n",
              prop.name, prop.major, prop.minor, prop.multiProcessorCount);

  // Rows checked: first and last, both sides of a 32-row tile edge, the middle.
  const int rows[] = {0, 1, 31, 32, M / 3, M / 2, M - 33, M - 1};
  const double u = std::ldexp(1.0, -24);
  std::vector<Case> cases;
  bool ok = true;
  uint32_t seed = 1;

  // 1. Correctness first, for both kernels on the same inputs.
  for (const Shape& sh : shapes) {
    const int K = sh.K, N = sh.N;
    auto a = random_vector((size_t)M * K, seed++);
    auto b = random_vector((size_t)K * N, seed++);
    auto bias = random_vector(N, seed++);
    Case c{sh, DeviceBuffer<float>(a.size()), DeviceBuffer<float>(b.size()),
           DeviceBuffer<float>(bias.size()), DeviceBuffer<float>((size_t)M * N)};
    c.a.upload(a.data());
    c.b.upload(b.data());
    c.bias.upload(bias.data());
    const double gamma = (K + 2) * u / (1.0 - (K + 2) * u);

    for (int i = 0; i < 2; ++i) {
      c.out.zero();  // so a kernel that writes nothing cannot pass on the other one's output
      matmul_forward(c.out.data(), c.a.data(), c.b.data(), c.bias.data(), M, K, N, kernels[i]);
      bool good = true;
      std::vector<float> got(N);
      for (int m : rows) {
        CUDA_CHECK(cudaMemcpy(got.data(), c.out.data() + (size_t)m * N, N * sizeof(float),
                              cudaMemcpyDeviceToHost));
        std::vector<float> a_row(a.begin() + (size_t)m * K, a.begin() + (size_t)(m + 1) * K);
        auto want = matmul_forward_ref(a_row, b, bias, 1, K, N);
        auto s = matmul_abs_sum_ref(a_row, b, bias, 1, K, N);
        for (int n = 0; n < N; ++n)
          good = good && std::fabs((double)got[n] - want[n]) <= gamma * s[n];
      }
      std::printf("check/%s/%-16s %s\n", kernel_names[i], sh.name, good ? "PASS" : "FAIL");
      ok &= good;
    }
    cases.push_back(std::move(c));
  }
  if (!ok) {
    std::printf("CHECKS FAILED: not timing wrong kernels\n");
    return 1;
  }

  // 2. Timing: one row per kernel and shape, then the speedup of tiled over naive.
  //    GB/s is "-": both kernels re-read a and b (from caches or shared memory), so bytes
  //    moved have no simple formula. GFLOP/s is the number to compare.
  print_bench_header();
  std::vector<double> speedup;
  for (Case& c : cases) {
    const int K = c.shape.K, N = c.shape.N;
    float median[2];
    for (int i = 0; i < 2; ++i) {
      auto r = bench_median([&] {
        matmul_forward(c.out.data(), c.a.data(), c.b.data(), c.bias.data(), M, K, N, kernels[i]);
      });
      char label[32];
      std::snprintf(label, sizeof label, "%s %s", kernel_names[i], c.shape.name);
      print_bench(label, r, 0.0, 2.0 * M * K * N);
      median[i] = r.median_ms;
    }
    speedup.push_back(median[0] / median[1]);
  }
  std::printf("\nspeedup (naive median / tiled median):\n");
  for (size_t i = 0; i < cases.size(); ++i)
    std::printf("  %-10s %6.2fx\n", cases[i].shape.name, speedup[i]);
  return 0;
}
