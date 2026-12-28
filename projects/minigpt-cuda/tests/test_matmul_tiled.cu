// Tests for the tiled matmul forward, run next to the naive kernel on the same inputs.
// Every random and exact case runs both MatmulKernel::Naive and MatmulKernel::Tiled against the
// CPU reference. Shapes sit on both sides of the 32 x 32 tile: 31, 32, 33, 63, 64, 65, K below
// one tile, K = 1, K = 1000 (31 full tiles plus 8), so partial tiles in M, N and K all occur.
//
// Tolerance for random inputs, per element: |got - ref| <= gamma(K + 2) * s[m, n], the same bound
// as tests/test_matmul.cu: gamma(j) = j * u / (1 - j * u), u = 2^-24 (FP32 unit roundoff) and
// s[m, n] = sum over k of |a[m, k] * b[k, n]| (+ |bias[n]|). Any order of FP32 multiply-adds over
// K products plus the bias is within gamma(K + 1) * s of the exact value (Higham, ch. 3); the
// extra term covers the reference's own single rounding. The tiled kernel's padded terms are
// 0 * 0, exact zeros, so they add no rounding and do not change the bound.
// Integer-valued inputs, the identity matrix and K = 0 give exact sums: bit-exact checks.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#include "common.cuh"
#include "kernels/matmul.cuh"
#include "matmul_ref.hpp"
#include "testing.hpp"

constexpr int kGuard = 7;            // floats past the end of out that must stay untouched
constexpr float kStale = -12345.0f;  // what out holds before the call

static const char* kernel_name(MatmulKernel k) {
  return k == MatmulKernel::Tiled ? "tiled" : "naive";
}

static bool check(bool cond, const char* name) {
  std::printf("%-34s %s\n", name, cond ? "PASS" : "FAIL");
  return cond;
}

// Runs matmul_forward with the chosen kernel. out gets kGuard guard floats after M * N.
static std::vector<float> run_gpu(MatmulKernel kernel, const std::vector<float>& a,
                                  const std::vector<float>& b, const std::vector<float>& bias,
                                  int M, int K, int N) {
  std::vector<float> out((size_t)M * N + kGuard, kStale);
  DeviceBuffer<float> d_a(a.size()), d_b(b.size()), d_bias(bias.size()), d_out(out.size());
  if (!a.empty()) d_a.upload(a.data());
  if (!b.empty()) d_b.upload(b.data());
  if (!bias.empty()) d_bias.upload(bias.data());
  d_out.upload(out.data());
  matmul_forward(d_out.data(), d_a.data(), d_b.data(), bias.empty() ? nullptr : d_bias.data(), M,
                 K, N, kernel);
  d_out.download(out.data());
  return out;
}

static bool guards_ok(const std::vector<float>& out, size_t n) {
  for (size_t i = n; i < out.size(); ++i)
    if (std::memcmp(&out[i], &kStale, sizeof(float)) != 0) return false;
  return true;
}

// Random inputs in [-1, 1], both kernels on the same data: each within gamma(K + 2) * s.
static bool random_case(int M, int K, int N, bool with_bias, uint32_t seed) {
  auto a = random_vector((size_t)M * K, seed);
  auto b = random_vector((size_t)K * N, seed + 1);
  std::vector<float> bias;
  if (with_bias) bias = random_vector(N, seed + 2);
  auto want = matmul_forward_ref(a, b, bias, M, K, N);
  auto s = matmul_abs_sum_ref(a, b, bias, M, K, N);
  const double u = std::ldexp(1.0, -24);
  const double gamma = (K + 2) * u / (1.0 - (K + 2) * u);

  bool all_ok = true;
  for (MatmulKernel kernel : {MatmulKernel::Naive, MatmulKernel::Tiled}) {
    auto got = run_gpu(kernel, a, b, bias, M, K, N);
    double worst = 0.0;  // largest |err| / tol seen; must stay <= 1
    size_t bad = want.size();
    for (size_t i = 0; i < want.size(); ++i) {
      const double err = std::fabs((double)got[i] - want[i]);
      const double tol = gamma * s[i];
      if (!(err <= tol)) { if (bad == want.size()) bad = i; continue; }  // NaN lands here too
      if (tol > 0 && err / tol > worst) worst = err / tol;
    }
    const bool guards = guards_ok(got, want.size());
    char label[64];
    std::snprintf(label, sizeof label, "%s/random/%dx%dx%d%s", kernel_name(kernel), M, K, N,
                  with_bias ? "+bias" : "");
    if (bad == want.size() && guards) {
      std::printf("%-34s PASS  max err/tol=%.3f\n", label, worst);
      continue;
    }
    all_ok = false;
    if (bad != want.size())
      std::printf("%-34s FAIL  first bad at (%zu, %zu): got %g want %g\n", label, bad / N,
                  bad % N, (double)got[bad], (double)want[bad]);
    else
      std::printf("%-34s FAIL  wrote past the end of out\n", label);
  }
  return all_ok;
}

// Integers in [-2, 2]: every product and partial sum is an integer far below 2^24, exact in FP32
// in any summation order, so both kernels must match the reference bit for bit.
// Adding +0.f turns a -0 from std::round into +0, so no sign-of-zero differences can appear.
static bool exact_case(int M, int K, int N, uint32_t seed) {
  auto to_int = [](std::vector<float> v) {
    for (float& x : v) x = std::round(2.f * x) + 0.f;
    return v;
  };
  auto a = to_int(random_vector((size_t)M * K, seed));
  auto b = to_int(random_vector((size_t)K * N, seed + 1));
  auto bias = to_int(random_vector(N, seed + 2));
  auto want = matmul_forward_ref(a, b, bias, M, K, N);
  bool all_ok = true;
  for (MatmulKernel kernel : {MatmulKernel::Naive, MatmulKernel::Tiled}) {
    auto got = run_gpu(kernel, a, b, bias, M, K, N);
    bool same = std::memcmp(got.data(), want.data(), want.size() * sizeof(float)) == 0;
    char label[64];
    std::snprintf(label, sizeof label, "%s/exact/%dx%dx%d+bias", kernel_name(kernel), M, K, N);
    all_ok &= check(same && guards_ok(got, want.size()), label);
  }
  return all_ok;
}

int main() {
  bool ok = true;
  const MatmulKernel tiled = MatmulKernel::Tiled;

  // 1. Random inputs, with and without bias, on shapes around the 32 x 32 tile:
  //    just below, equal to and just above one tile (31, 32, 33) and two tiles (63, 64, 65);
  //    K below one tile (17, 7) and K = 1; a long dot product with a partial last tile
  //    (K = 1000 = 31 * 32 + 8); one column (N = 1, 31 of 32 threads per row idle);
  //    many blocks in y (M = 2000); odd shapes from Day 8; a slice of a GPT-2 small layer.
  const int shapes[][3] = {{31, 31, 31},  {32, 32, 32},  {33, 33, 33},  {63, 64, 65},
                           {65, 63, 64},  {64, 65, 63},  {65, 17, 95},  {100, 1, 100},
                           {1, 1, 1},     {1, 1000, 1},  {33, 7, 1},    {2000, 3, 5},
                           {37, 53, 29},  {129, 65, 257}, {64, 768, 256}};
  uint32_t seed = 1;
  for (const auto& s : shapes)
    for (bool with_bias : {false, true}) ok &= random_case(s[0], s[1], s[2], with_bias, seed += 3);

  // 2. Exact sums, bit-exact for both kernels. 4097 terms of |product| <= 4 plus |bias| <= 2
  //    stay below 2^15, far inside the 2^24 range where FP32 integers are exact.
  ok &= exact_case(33, 65, 31, 101);
  ok &= exact_case(64, 64, 64, 102);
  ok &= exact_case(1, 4097, 3, 103);
  ok &= exact_case(65, 17, 95, 104);

  // 3. Known values, worked by hand: [[1, 2, 3], [4, 5, 6]] · [[7, 8], [9, 10], [11, 12]]
  //    = [[58, 64], [139, 154]], plus bias [0.5, -1]. One partial tile in every dimension.
  {
    std::vector<float> a = {1, 2, 3, 4, 5, 6}, b = {7, 8, 9, 10, 11, 12}, bias = {0.5f, -1.f};
    auto got = run_gpu(tiled, a, b, bias, 2, 3, 2);
    const bool guards = guards_ok(got, 4);
    got.resize(4);
    ok &= check(guards && got == std::vector<float>({58.5f, 63.f, 139.5f, 153.f}),
                "tiled/known/2x3x2+bias");
  }

  // 4. Identity: a · I = a exactly (one non-zero term per sum). K = 37 spans two tiles of k,
  //    so the second tile is mostly padding.
  {
    const int M = 45, K = 37;
    auto a = random_vector((size_t)M * K, 201);
    std::vector<float> eye((size_t)K * K, 0.f);
    for (int k = 0; k < K; ++k) eye[(size_t)k * K + k] = 1.f;
    auto got = run_gpu(tiled, a, eye, {}, M, K, K);
    bool same = std::memcmp(got.data(), a.data(), a.size() * sizeof(float)) == 0;
    ok &= check(same && guards_ok(got, a.size()), "tiled/identity/45x37");
  }

  // 5. K = 0: no tile is loaded; out is bias on every row, or zeros. a and b are null.
  {
    const int M = 9, N = 33;
    auto bias = random_vector(N, 301);
    std::vector<float> want_bias((size_t)M * N), want_zero((size_t)M * N, 0.f);
    for (int m = 0; m < M; ++m)
      for (int n = 0; n < N; ++n) want_bias[(size_t)m * N + n] = bias[n];
    auto got_bias = run_gpu(tiled, {}, {}, bias, M, 0, N);
    auto got_zero = run_gpu(tiled, {}, {}, {}, M, 0, N);
    bool g = std::memcmp(got_bias.data(), want_bias.data(), want_bias.size() * 4) == 0 &&
             std::memcmp(got_zero.data(), want_zero.data(), want_zero.size() * 4) == 0 &&
             guards_ok(got_bias, want_bias.size()) && guards_ok(got_zero, want_zero.size());
    ok &= check(g, "tiled/empty-k/K=0");
  }

  // 6. M == 0 or N == 0: nothing to compute. No launch, null pointers accepted, no error.
  {
    matmul_forward(nullptr, nullptr, nullptr, nullptr, 0, 5, 7, tiled);
    matmul_forward(nullptr, nullptr, nullptr, nullptr, 5, 7, 0, tiled);
    CUDA_CHECK(cudaDeviceSynchronize());
    ok &= check(cudaGetLastError() == cudaSuccess, "tiled/empty/M=0,N=0");
  }

  std::printf("%s\n", ok ? "ALL PASS" : "SOME TESTS FAILED");
  return ok ? 0 : 1;
}
