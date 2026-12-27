// Tests for the naive matmul forward (out = a · b + bias) against the CPU reference.
// Shapes are odd on purpose (e.g. 37 x 53 x 29): M not a multiple of the 8-row block and N not
// a multiple of the 32-column block, so edge blocks have threads that must do nothing.
//
// Tolerance for random inputs, per element: |got - ref| <= gamma(K + 2) * s[m, n], with
// gamma(j) = j * u / (1 - j * u), u = 2^-24 (FP32 unit roundoff) and s[m, n] = sum over k of
// |a[m, k] * b[k, n]| (+ |bias[n]|). The FP32 kernel sums K products plus the bias, so it is
// within gamma(K + 1) * s of the exact value in any summation order, with or without FMA
// (Higham, ch. 3). The reference is exact to within one float rounding (u * s) plus a double
// summation error far below that, which the extra term of gamma(K + 2) covers. The bound
// grows with the reduction length K and needs no guessed constant.
// Integer-valued inputs, the identity matrix and K = 0 give exact sums, so those must match
// bit for bit.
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

static bool check(bool cond, const char* name) {
  std::printf("%-28s %s\n", name, cond ? "PASS" : "FAIL");
  return cond;
}

// Runs matmul_forward on the device. out gets kGuard guard floats; returns all M * N + kGuard.
static std::vector<float> run_gpu(const std::vector<float>& a, const std::vector<float>& b,
                                  const std::vector<float>& bias, int M, int K, int N) {
  std::vector<float> out((size_t)M * N + kGuard, kStale);
  DeviceBuffer<float> d_a(a.size()), d_b(b.size()), d_bias(bias.size()), d_out(out.size());
  if (!a.empty()) d_a.upload(a.data());
  if (!b.empty()) d_b.upload(b.data());
  if (!bias.empty()) d_bias.upload(bias.data());
  d_out.upload(out.data());
  matmul_forward(d_out.data(), d_a.data(), d_b.data(), bias.empty() ? nullptr : d_bias.data(), M,
                 K, N);
  d_out.download(out.data());
  return out;
}

static bool guards_ok(const std::vector<float>& out, size_t n) {
  for (size_t i = n; i < out.size(); ++i)
    if (std::memcmp(&out[i], &kStale, sizeof(float)) != 0) return false;
  return true;
}

// Random inputs in [-1, 1]: every element within the gamma(K + 2) bound, guards untouched.
static bool random_case(int M, int K, int N, bool with_bias, uint32_t seed) {
  auto a = random_vector((size_t)M * K, seed);
  auto b = random_vector((size_t)K * N, seed + 1);
  std::vector<float> bias;
  if (with_bias) bias = random_vector(N, seed + 2);
  auto got = run_gpu(a, b, bias, M, K, N);
  auto want = matmul_forward_ref(a, b, bias, M, K, N);
  auto s = matmul_abs_sum_ref(a, b, bias, M, K, N);

  const double u = std::ldexp(1.0, -24);
  const double gamma = (K + 2) * u / (1.0 - (K + 2) * u);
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
  std::snprintf(label, sizeof label, "random/%dx%dx%d%s", M, K, N, with_bias ? "+bias" : "");
  if (bad == want.size() && guards) {
    std::printf("%-28s PASS  max err/tol=%.3f\n", label, worst);
    return true;
  }
  if (bad != want.size())
    std::printf("%-28s FAIL  first bad at (%zu, %zu): got %g want %g\n", label, bad / N, bad % N,
                (double)got[bad], (double)want[bad]);
  else
    std::printf("%-28s FAIL  wrote past the end of out\n", label);
  return false;
}

// Integers in [-2, 2]: every product and partial sum is an integer far below 2^24, so FP32
// represents each one exactly and any summation order gives the same, exact float.
// Adding +0.f turns a -0 from std::round into +0, so no sign-of-zero differences can appear.
static bool exact_case(int M, int K, int N, uint32_t seed) {
  auto to_int = [](std::vector<float> v) {
    for (float& x : v) x = std::round(2.f * x) + 0.f;
    return v;
  };
  auto a = to_int(random_vector((size_t)M * K, seed));
  auto b = to_int(random_vector((size_t)K * N, seed + 1));
  auto bias = to_int(random_vector(N, seed + 2));
  auto got = run_gpu(a, b, bias, M, K, N);
  auto want = matmul_forward_ref(a, b, bias, M, K, N);
  bool same = std::memcmp(got.data(), want.data(), want.size() * sizeof(float)) == 0;
  char label[64];
  std::snprintf(label, sizeof label, "exact/%dx%dx%d+bias", M, K, N);
  return check(same && guards_ok(got, want.size()), label);
}

int main() {
  bool ok = true;

  // 1. Random inputs on odd shapes, with and without bias. Covers: a single element; a single
  //    long dot product (K = 1000); one row wider than 24 warps (N = 769); one column
  //    (N = 1, so 31 of every 32 threads in x are idle); exact multiples of the block (8, 32);
  //    grids of several blocks in both dimensions; a slice of a GPT-2 small layer.
  const int shapes[][3] = {{37, 53, 29}, {1, 1, 1},   {1, 1000, 1}, {1, 768, 769}, {33, 7, 1},
                           {8, 8, 32},   {129, 65, 257}, {300, 5, 31}, {64, 768, 256}};
  uint32_t seed = 1;
  for (const auto& s : shapes)
    for (bool with_bias : {false, true}) ok &= random_case(s[0], s[1], s[2], with_bias, seed += 3);

  // 2. Exact sums: bit-exact against the reference. 4097 terms of |product| <= 4 plus |bias| <= 2
  //    stay below 2^15, far inside the 2^24 range where FP32 integers are exact.
  ok &= exact_case(37, 53, 29, 101);
  ok &= exact_case(1, 4097, 3, 102);
  ok &= exact_case(65, 17, 95, 103);

  // 3. Known values, worked by hand: [[1, 2, 3], [4, 5, 6]] · [[7, 8], [9, 10], [11, 12]]
  //    = [[58, 64], [139, 154]], plus bias [0.5, -1].
  {
    std::vector<float> a = {1, 2, 3, 4, 5, 6}, b = {7, 8, 9, 10, 11, 12}, bias = {0.5f, -1.f};
    auto got = run_gpu(a, b, bias, 2, 3, 2);
    got.resize(4);
    ok &= check(got == std::vector<float>({58.5f, 63.f, 139.5f, 153.f}), "known/2x3x2+bias");
  }

  // 4. Identity: a · I = a exactly (each sum has one non-zero term, a[m, k] * 1).
  {
    const int M = 37, K = 29;
    auto a = random_vector((size_t)M * K, 201);
    std::vector<float> eye((size_t)K * K, 0.f);
    for (int k = 0; k < K; ++k) eye[(size_t)k * K + k] = 1.f;
    auto got = run_gpu(a, eye, {}, M, K, K);
    bool same = std::memcmp(got.data(), a.data(), a.size() * sizeof(float)) == 0;
    ok &= check(same && guards_ok(got, a.size()), "identity/37x29");
  }

  // 5. K = 0: an empty sum. out must be overwritten with bias on every row, or with zeros.
  //    a and b are null (allowed when K == 0).
  {
    const int M = 9, N = 33;
    auto bias = random_vector(N, 301);
    std::vector<float> want_bias((size_t)M * N), want_zero((size_t)M * N, 0.f);
    for (int m = 0; m < M; ++m)
      for (int n = 0; n < N; ++n) want_bias[(size_t)m * N + n] = bias[n];
    auto got_bias = run_gpu({}, {}, bias, M, 0, N);
    auto got_zero = run_gpu({}, {}, {}, M, 0, N);
    bool g = std::memcmp(got_bias.data(), want_bias.data(), want_bias.size() * 4) == 0 &&
             std::memcmp(got_zero.data(), want_zero.data(), want_zero.size() * 4) == 0 &&
             guards_ok(got_bias, want_bias.size()) && guards_ok(got_zero, want_zero.size());
    ok &= check(g, "empty-k/K=0");
  }

  // 6. M == 0 or N == 0: nothing to compute. No launch, null pointers accepted, no error.
  {
    matmul_forward(nullptr, nullptr, nullptr, nullptr, 0, 5, 7);
    matmul_forward(nullptr, nullptr, nullptr, nullptr, 5, 7, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    ok &= check(cudaGetLastError() == cudaSuccess, "empty/M=0,N=0");
  }

  std::printf("%s\n", ok ? "ALL PASS" : "SOME TESTS FAILED");
  return ok ? 0 : 1;
}
