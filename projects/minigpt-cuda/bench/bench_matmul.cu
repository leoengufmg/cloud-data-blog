// Naive matmul benchmark at the four linear-layer shapes of a GPT-2 small block, for a batch
// of B = 8 sequences of T = 1024 tokens (M = 8,192 rows):
//   qkv        (M, 768)  · (768, 2304)   attention input projection
//   attn proj  (M, 768)  · (768, 768)    attention output projection
//   mlp fc     (M, 768)  · (768, 3072)   MLP expansion
//   mlp proj   (M, 3072) · (3072, 768)   MLP contraction
// Every case has a bias, like GPT-2's linear layers. FLOPs = 2 * M * K * N (one multiply and
// one add per term; the M * N bias adds are left out, under 0.07% of the total).
// A full CPU check would take minutes at these sizes, so each case is checked on 8 whole rows
// of out (first, last, both sides of block edges, the middle) before it is timed.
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

int main() {
  const int M = 8 * 1024;
  const Shape shapes[] = {{"qkv", 768, 2304}, {"attn proj", 768, 768}, {"mlp fc", 768, 3072},
                          {"mlp proj", 3072, 768}};

  int dev = 0;
  cudaDeviceProp prop;
  CUDA_CHECK(cudaGetDevice(&dev));
  CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
  std::printf("device: %s (sm_%d%d), %d SMs; compare GFLOP/s with its FP32 peak (datasheet)\n",
              prop.name, prop.major, prop.minor, prop.multiProcessorCount);

  struct Case {
    Shape shape;
    DeviceBuffer<float> a, b, bias, out;
  };
  std::vector<Case> cases;
  const int rows[] = {0, 1, 7, 8, M / 3, M / 2, M - 2, M - 1};
  const double u = std::ldexp(1.0, -24);

  // 1. Correctness first: the same gamma(K + 2) * s bound as tests/test_matmul.cu.
  bool ok = true;
  uint32_t seed = 1;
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
    matmul_forward(c.out.data(), c.a.data(), c.b.data(), c.bias.data(), M, K, N);

    const double gamma = (K + 2) * u / (1.0 - (K + 2) * u);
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
    std::printf("check/%-22s %s\n", sh.name, good ? "PASS" : "FAIL");
    ok &= good;
    cases.push_back(std::move(c));
  }
  if (!ok) {
    std::printf("CHECKS FAILED: not timing wrong kernels\n");
    return 1;
  }

  // 2. Timing. Memory traffic is not reported: the naive kernel re-reads a and b through the
  //    caches many times, so "bytes moved" has no simple formula. GFLOP/s is the number.
  print_bench_header();
  for (Case& c : cases) {
    const int K = c.shape.K, N = c.shape.N;
    auto r = bench_median(
        [&] { matmul_forward(c.out.data(), c.a.data(), c.b.data(), c.bias.data(), M, K, N); });
    print_bench(c.shape.name, r, 0.0, 2.0 * M * K * N);
  }
  return 0;
}
