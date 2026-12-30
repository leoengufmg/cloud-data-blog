// Matmul backward vs forward at the four linear-layer shapes of a GPT-2 small block, for a batch
// of B = 8 sequences of T = 1024 tokens (M = 8,192 rows), all with MatmulKernel::RegTiled:
//   qkv        (M, 768)  · (768, 2304)      attn proj  (M, 768)  · (768, 768)
//   mlp fc     (M, 768)  · (768, 3072)      mlp proj   (M, 3072) · (3072, 768)
// Rows printed per shape:
//   fwd     out = a · b + bias                          2 * M * K * N FLOPs
//   bwd     matmul_backward: da, db and dbias          4 * M * K * N + M * N FLOPs
//   T(b)    transpose of b (K x N) into scratch         bytes: read + write K * N floats
//   da      dout · bᵀ on the transposed copy           2 * M * K * N FLOPs
//   T(a)    transpose of a (M x K) into scratch         bytes: read + write M * K floats
//   db      aᵀ · dout on the transposed copy           2 * M * K * N FLOPs
//   dbias   column sum of dout                          bytes: read M * N, write N floats
// The parts are timed one at a time, so their sum can differ a little from the bwd row.
// Before timing, every shape is checked: 8 rows of da, 8 rows of db and all of dbias against the
// CPU reference, with the gamma(L + 1) * s bound of tests/test_matmul_backward.cu.
#include <cmath>
#include <cstdint>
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

// true when every got[i] is within gamma(L + 1) * s[i] of want[i].
static bool within(const float* got, const std::vector<float>& want,
                   const std::vector<double>& s, int L) {
  const double u = std::ldexp(1.0, -24);
  const double gamma = (L + 1) * u / (1.0 - (L + 1) * u);
  for (size_t i = 0; i < want.size(); ++i)
    if (!(std::fabs((double)got[i] - want[i]) <= gamma * s[i])) return false;
  return true;
}

int main() {
  const int M = 8 * 1024;
  const Shape shapes[] = {{"qkv", 768, 2304}, {"attn proj", 768, 768}, {"mlp fc", 768, 3072},
                          {"mlp proj", 3072, 768}};
  const MatmulKernel kernel = MatmulKernel::RegTiled;

  int dev = 0;
  cudaDeviceProp prop;
  CUDA_CHECK(cudaGetDevice(&dev));
  CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
  std::printf("device: %s (sm_%d%d), %d SMs; peak DRAM bandwidth ~%.0f GB/s (estimate)\n",
              prop.name, prop.major, prop.minor, prop.multiProcessorCount,
              peak_bandwidth_gbs(dev));

  // Rows of da and db checked: first and last, both sides of a 64-row block edge, the middle.
  auto pick_rows = [](int n) {
    return std::vector<int>{0, 1, 63 % n, 64 % n, n / 3, n / 2, n - 65 > 0 ? n - 65 : 0, n - 1};
  };
  std::vector<double> ratio;  // bwd / fwd median time per shape
  uint32_t seed = 1;
  print_bench_header();
  for (const Shape& sh : shapes) {
    const int K = sh.K, N = sh.N;
    auto a = random_vector((size_t)M * K, seed++);
    auto b = random_vector((size_t)K * N, seed++);
    auto bias = random_vector(N, seed++);
    auto dout = random_vector((size_t)M * N, seed++);
    DeviceBuffer<float> d_a(a.size()), d_b(b.size()), d_bias(N), d_out((size_t)M * N),
        d_dout(dout.size()), d_da(a.size()), d_db(b.size()), d_dbias(N),
        d_scratch(matmul_backward_scratch_floats(M, K, N));
    d_a.upload(a.data());
    d_b.upload(b.data());
    d_bias.upload(bias.data());
    d_dout.upload(dout.data());

    // 1. Correctness first. Each check calls the reference on a slice: a 1-row problem for a
    //    row of da, a K = 1 problem (one column of a, one row of b) for a row of db and dbias.
    d_da.zero();
    d_db.zero();
    d_dbias.zero();
    matmul_backward(d_da.data(), d_db.data(), d_dbias.data(), d_dout.data(), d_a.data(),
                    d_b.data(), M, K, N, d_scratch.data(), kernel);
    CUDA_CHECK(cudaDeviceSynchronize());
    bool good = true;
    std::vector<float> got_da(K), got_db(N), got_dbias(N);
    for (int m : pick_rows(M)) {
      CUDA_CHECK(cudaMemcpy(got_da.data(), d_da.data() + (size_t)m * K, K * sizeof(float),
                            cudaMemcpyDeviceToHost));
      std::vector<float> dout_row(dout.begin() + (size_t)m * N, dout.begin() + (size_t)(m + 1) * N);
      std::vector<float> a_row(a.begin() + (size_t)m * K, a.begin() + (size_t)(m + 1) * K);
      auto ref = matmul_backward_ref(dout_row, a_row, b, 1, K, N);
      good = good && within(got_da.data(), ref.da, ref.da_abs, N);
    }
    d_dbias.download(got_dbias.data());
    for (int k : pick_rows(K)) {
      CUDA_CHECK(cudaMemcpy(got_db.data(), d_db.data() + (size_t)k * N, N * sizeof(float),
                            cudaMemcpyDeviceToHost));
      std::vector<float> a_col(M), b_row(b.begin() + (size_t)k * N, b.begin() + (size_t)(k + 1) * N);
      for (int m = 0; m < M; ++m) a_col[m] = a[(size_t)m * K + k];
      auto ref = matmul_backward_ref(dout, a_col, b_row, M, 1, N);
      good = good && within(got_db.data(), ref.db, ref.db_abs, M);
      if (k == 0) good = good && within(got_dbias.data(), ref.dbias, ref.dbias_abs, M);
    }
    std::printf("check/%-10s %s\n", sh.name, good ? "PASS" : "FAIL");
    if (!good) {
      std::printf("CHECKS FAILED: not timing wrong kernels\n");
      return 1;
    }

    // 2. Timing.
    const double mkn = (double)M * K * N;
    char label[40];
    auto report = [&](const char* part, const BenchResult& r, double bytes, double flops) {
      std::snprintf(label, sizeof label, "%-5s %s", part, sh.name);
      print_bench(label, r, bytes, flops);
    };
    auto fwd = bench_median([&] {
      matmul_forward(d_out.data(), d_a.data(), d_b.data(), d_bias.data(), M, K, N, kernel);
    });
    report("fwd", fwd, 0.0, 2.0 * mkn);
    auto bwd = bench_median([&] {
      matmul_backward(d_da.data(), d_db.data(), d_dbias.data(), d_dout.data(), d_a.data(),
                      d_b.data(), M, K, N, d_scratch.data(), kernel);
    });
    report("bwd", bwd, 0.0, 4.0 * mkn + (double)M * N);
    report("T(b)", bench_median([&] { matmul_transpose(d_scratch.data(), d_b.data(), K, N); }),
           2.0 * 4.0 * K * N, 0.0);
    report("da", bench_median([&] {  // scratch holds bᵀ from the T(b) runs above
             matmul_forward(d_da.data(), d_dout.data(), d_scratch.data(), nullptr, M, N, K, kernel);
           }),
           0.0, 2.0 * mkn);
    report("T(a)", bench_median([&] { matmul_transpose(d_scratch.data(), d_a.data(), M, K); }),
           2.0 * 4.0 * M * K, 0.0);
    report("db", bench_median([&] {  // scratch holds aᵀ from the T(a) runs above
             matmul_forward(d_db.data(), d_scratch.data(), d_dout.data(), nullptr, K, M, N, kernel);
           }),
           0.0, 2.0 * mkn);
    report("dbias", bench_median([&] {
             matmul_bias_backward(d_dbias.data(), d_dout.data(), M, N);
           }),
           4.0 * ((double)M * N + N), 0.0);
    ratio.push_back(bwd.median_ms / fwd.median_ms);
  }

  // Two matmuls of the forward's size, plus two transposes and a column sum: expect a bit
  // over 2. Well above that means the transposes or the transposed products are slow.
  std::printf("\nbwd / fwd median time:\n");
  for (size_t i = 0; i < ratio.size(); ++i)
    std::printf("  %-10s %6.2fx\n", shapes[i].name, ratio[i]);
  return 0;
}
