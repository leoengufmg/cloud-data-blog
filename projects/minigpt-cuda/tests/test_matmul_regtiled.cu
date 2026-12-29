// Tests for the register-tiled matmul forward (MatmulKernel::RegTiled).
// Each thread computes 4 x 4 outputs of a 64 x 64 block tile and walks k in steps of 16, so the
// shapes sit on both sides of 64 (63, 64, 65, 127, 128, 129) and of 16 for K (15, 16, 17), with
// partial blocks, partial thread fragments (M = 70: only 6 of the 16 thread rows of the second
// block hold valid rows) and partial k steps (K = 1000 = 62 * 16 + 8).
// The kernel has two load paths: float4 loads when K and N are multiples of 4 and a and b are
// 16-byte aligned, scalar loads otherwise. Every case states the path it expects and checks it
// with matmul_regtiled_vector_loads, so both paths are covered on purpose, including pointers
// shifted by one float (K and N multiples of 4, but misaligned: scalar path).
//
// Tolerance for random inputs, per element: |got - ref| <= gamma(K + 2) * s[m, n], as in
// tests/test_matmul.cu: gamma(j) = j * u / (1 - j * u), u = 2^-24 (FP32 unit roundoff),
// s[m, n] = sum over k of |a[m, k] * b[k, n]| (+ |bias[n]|). Any order of FP32 multiply-adds
// over K products plus the bias is within gamma(K + 1) * s of the exact value (Higham, ch. 3);
// the extra term covers the reference's own rounding. Padded terms are 0 * 0, exact zeros.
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
const MatmulKernel kRt = MatmulKernel::RegTiled;

enum class Path { Vec, Scalar };

static bool check(bool cond, const char* name) {
  std::printf("%-40s %s\n", name, cond ? "PASS" : "FAIL");
  return cond;
}

// Runs the RegTiled kernel. a and b are placed `shift` floats past the start of their device
// buffers (shift = 1 makes them misaligned for float4). out gets kGuard guard floats after M * N.
// path_ok reports whether the kernel took the expected load path.
static std::vector<float> run_gpu(const std::vector<float>& a, const std::vector<float>& b,
                                  const std::vector<float>& bias, int M, int K, int N, int shift,
                                  Path want_path, bool* path_ok) {
  std::vector<float> out((size_t)M * N + kGuard, kStale);
  DeviceBuffer<float> d_a(a.size() + shift), d_b(b.size() + shift), d_bias(bias.size()),
      d_out(out.size());
  float* pa = d_a.size() ? d_a.data() + shift : nullptr;
  float* pb = d_b.size() ? d_b.data() + shift : nullptr;
  if (!a.empty())
    CUDA_CHECK(cudaMemcpy(pa, a.data(), a.size() * sizeof(float), cudaMemcpyHostToDevice));
  if (!b.empty())
    CUDA_CHECK(cudaMemcpy(pb, b.data(), b.size() * sizeof(float), cudaMemcpyHostToDevice));
  if (!bias.empty()) d_bias.upload(bias.data());
  d_out.upload(out.data());
  *path_ok = matmul_regtiled_vector_loads(pa, pb, K, N) == (want_path == Path::Vec);
  matmul_forward(d_out.data(), pa, pb, bias.empty() ? nullptr : d_bias.data(), M, K, N, kRt);
  d_out.download(out.data());
  return out;
}

static bool guards_ok(const std::vector<float>& out, size_t n) {
  for (size_t i = n; i < out.size(); ++i)
    if (std::memcmp(&out[i], &kStale, sizeof(float)) != 0) return false;
  return true;
}

static const char* path_name(Path p) { return p == Path::Vec ? "vec" : "scalar"; }

// Random inputs in [-1, 1]: every element within gamma(K + 2) * s of the reference.
static bool random_case(int M, int K, int N, bool with_bias, int shift, Path path, uint32_t seed) {
  auto a = random_vector((size_t)M * K, seed);
  auto b = random_vector((size_t)K * N, seed + 1);
  std::vector<float> bias;
  if (with_bias) bias = random_vector(N, seed + 2);
  auto want = matmul_forward_ref(a, b, bias, M, K, N);
  auto s = matmul_abs_sum_ref(a, b, bias, M, K, N);
  const double u = std::ldexp(1.0, -24);
  const double gamma = (K + 2) * u / (1.0 - (K + 2) * u);

  bool path_ok = false;
  auto got = run_gpu(a, b, bias, M, K, N, shift, path, &path_ok);
  double worst = 0.0;  // largest |err| / tol seen; must stay <= 1
  size_t bad = want.size();
  for (size_t i = 0; i < want.size(); ++i) {
    const double err = std::fabs((double)got[i] - want[i]);
    const double tol = gamma * s[i];
    if (!(err <= tol)) { if (bad == want.size()) bad = i; continue; }  // NaN lands here too
    if (tol > 0 && err / tol > worst) worst = err / tol;
  }
  const bool guards = guards_ok(got, want.size());
  char label[80];
  std::snprintf(label, sizeof label, "random/%s/%dx%dx%d%s%s", path_name(path), M, K, N,
                with_bias ? "+bias" : "", shift ? "+shift" : "");
  if (bad == want.size() && guards && path_ok) {
    std::printf("%-40s PASS  max err/tol=%.3f\n", label, worst);
    return true;
  }
  if (!path_ok)
    std::printf("%-40s FAIL  expected the %s load path\n", label, path_name(path));
  else if (bad != want.size())
    std::printf("%-40s FAIL  first bad at (%zu, %zu): got %g want %g\n", label, bad / N, bad % N,
                (double)got[bad], (double)want[bad]);
  else
    std::printf("%-40s FAIL  wrote past the end of out\n", label);
  return false;
}

// Integers in [-2, 2]: every product and partial sum is an integer far below 2^24, exact in FP32
// in any summation order, so the kernel must match the reference bit for bit.
// Adding +0.f turns a -0 from std::round into +0, so no sign-of-zero differences can appear.
static bool exact_case(int M, int K, int N, int shift, Path path, uint32_t seed) {
  auto to_int = [](std::vector<float> v) {
    for (float& x : v) x = std::round(2.f * x) + 0.f;
    return v;
  };
  auto a = to_int(random_vector((size_t)M * K, seed));
  auto b = to_int(random_vector((size_t)K * N, seed + 1));
  auto bias = to_int(random_vector(N, seed + 2));
  auto want = matmul_forward_ref(a, b, bias, M, K, N);
  bool path_ok = false;
  auto got = run_gpu(a, b, bias, M, K, N, shift, path, &path_ok);
  bool same = std::memcmp(got.data(), want.data(), want.size() * sizeof(float)) == 0;
  char label[80];
  std::snprintf(label, sizeof label, "exact/%s/%dx%dx%d+bias%s", path_name(path), M, K, N,
                shift ? "+shift" : "");
  return check(same && guards_ok(got, want.size()) && path_ok, label);
}

int main() {
  bool ok = true;
  uint32_t seed = 1;

  // 1. Random inputs, with and without bias.
  //    Vector path (K and N multiples of 4, aligned): one block exactly (64^3), one block plus a
  //    sliver in every dimension (65 x 68 x 132), two blocks of rows plus one (129 x 128 x 128),
  //    K = 4 (one partial k step), K = 1000 (partial last step), M = 70 (partial thread
  //    fragments), N = 4 (60 of 64 columns idle), a slice of a GPT-2 small layer.
  const int vec_shapes[][3] = {{64, 64, 64},  {65, 68, 132}, {129, 128, 128}, {63, 4, 60},
                               {70, 1000, 8}, {1, 16, 4},    {200, 20, 4},    {64, 768, 256}};
  for (const auto& s : vec_shapes)
    for (bool with_bias : {false, true})
      ok &= random_case(s[0], s[1], s[2], with_bias, 0, Path::Vec, seed += 3);

  //    Scalar path (K or N not a multiple of 4): sizes around 64 and 16, K = 1, a single
  //    element, one long dot product, one column, the odd shapes of Day 8.
  const int scalar_shapes[][3] = {{63, 63, 63},   {65, 65, 65}, {127, 17, 129}, {128, 15, 130},
                                  {100, 1, 100},  {1, 1, 1},    {1, 1001, 1},   {33, 7, 1},
                                  {2000, 3, 5},   {37, 53, 29}, {129, 65, 257}, {70, 16, 66}};
  for (const auto& s : scalar_shapes)
    for (bool with_bias : {false, true})
      ok &= random_case(s[0], s[1], s[2], with_bias, 0, Path::Scalar, seed += 3);

  //    Misaligned: K and N multiples of 4, but a and b start one float into their buffers, so
  //    float4 loads would be unaligned. The kernel must fall back to scalar loads.
  ok &= random_case(65, 68, 132, true, 1, Path::Scalar, seed += 3);
  ok &= random_case(64, 768, 256, false, 1, Path::Scalar, seed += 3);

  // 2. Exact sums, bit-exact, on both paths. 4097 terms of |product| <= 4 plus |bias| <= 2 stay
  //    below 2^15, far inside the 2^24 range where FP32 integers are exact.
  ok &= exact_case(65, 68, 132, 0, Path::Vec, 101);
  ok &= exact_case(128, 64, 64, 0, Path::Vec, 102);
  ok &= exact_case(1, 4096, 4, 0, Path::Vec, 103);
  ok &= exact_case(65, 17, 95, 0, Path::Scalar, 104);
  ok &= exact_case(1, 4097, 3, 0, Path::Scalar, 105);
  ok &= exact_case(70, 64, 68, 1, Path::Scalar, 106);

  // 3. Known values, worked by hand: [[1, 2, 3], [4, 5, 6]] · [[7, 8], [9, 10], [11, 12]]
  //    = [[58, 64], [139, 154]], plus bias [0.5, -1]. One thread of 256 holds both rows.
  {
    std::vector<float> a = {1, 2, 3, 4, 5, 6}, b = {7, 8, 9, 10, 11, 12}, bias = {0.5f, -1.f};
    bool path_ok = false;
    auto got = run_gpu(a, b, bias, 2, 3, 2, 0, Path::Scalar, &path_ok);
    const bool guards = guards_ok(got, 4);
    got.resize(4);
    ok &= check(path_ok && guards && got == std::vector<float>({58.5f, 63.f, 139.5f, 153.f}),
                "known/scalar/2x3x2+bias");
  }

  // 4. Identity: a · I = a exactly (one non-zero term per sum). K = N = 68 spans two blocks of
  //    columns and five k steps, the last one partial (68 = 4 * 16 + 4).
  {
    const int M = 45, K = 68;
    auto a = random_vector((size_t)M * K, 201);
    std::vector<float> eye((size_t)K * K, 0.f);
    for (int k = 0; k < K; ++k) eye[(size_t)k * K + k] = 1.f;
    bool path_ok = false;
    auto got = run_gpu(a, eye, {}, M, K, K, 0, Path::Vec, &path_ok);
    bool same = std::memcmp(got.data(), a.data(), a.size() * sizeof(float)) == 0;
    ok &= check(path_ok && same && guards_ok(got, a.size()), "identity/vec/45x68");
  }

  // 5. K = 0: no tile is loaded; out is bias on every row, or zeros. a and b are null.
  {
    const int M = 9, N = 70;
    auto bias = random_vector(N, 301);
    std::vector<float> want_bias((size_t)M * N), want_zero((size_t)M * N, 0.f);
    for (int m = 0; m < M; ++m)
      for (int n = 0; n < N; ++n) want_bias[(size_t)m * N + n] = bias[n];
    bool p1 = false, p2 = false;  // path is irrelevant here: no k step runs
    auto got_bias = run_gpu({}, {}, bias, M, 0, N, 0, Path::Scalar, &p1);
    auto got_zero = run_gpu({}, {}, {}, M, 0, N, 0, Path::Scalar, &p2);
    bool g = std::memcmp(got_bias.data(), want_bias.data(), want_bias.size() * 4) == 0 &&
             std::memcmp(got_zero.data(), want_zero.data(), want_zero.size() * 4) == 0 &&
             guards_ok(got_bias, want_bias.size()) && guards_ok(got_zero, want_zero.size());
    ok &= check(g, "empty-k/K=0");
  }

  // 6. M == 0 or N == 0: nothing to compute. No launch, null pointers accepted, no error.
  {
    matmul_forward(nullptr, nullptr, nullptr, nullptr, 0, 5, 7, kRt);
    matmul_forward(nullptr, nullptr, nullptr, nullptr, 5, 7, 0, kRt);
    CUDA_CHECK(cudaDeviceSynchronize());
    ok &= check(cudaGetLastError() == cudaSuccess, "empty/M=0,N=0");
  }

  std::printf("%s\n", ok ? "ALL PASS" : "SOME TESTS FAILED");
  return ok ? 0 : 1;
}
