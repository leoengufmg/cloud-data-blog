// Tests for LayerNorm forward against the double CPU reference in ref/layernorm_ref.hpp.
// Row lengths C include 1, 31, 33, 63, 65, 100, 767 and 769 (not multiples of the 32-lane
// warp) and N includes counts that are not multiples of the 8 warps in a block, plus one large
// enough that warps loop over several rows.
//
// Tolerances. Let k = ceil(C / 32) + 5: each lane adds up to ceil(C / 32) values in sequence,
// then the warp adds partial sums in 5 shuffle steps, so every rounded sum passes through at
// most k additions. With eps = 2^-24 and A = max |x| in the row:
//   mean   error <= (k + 1) eps A                      (sum, then the division by C)
//   rstd   relative error <= (k / 2 + 4) eps, plus (mean error * rstd)^2 / 2 from squaring
//          around a slightly wrong mean
//   xhat = (x - mean) * rstd: error <= mean error * rstd + |xhat| * (rstd error + 2 eps)
//   out  = xhat * w + b: error <= |w| * xhat error + eps (|xhat * w| + |out|)
// With g = 2^-21 (k + 6) = 8 (k + 6) eps and r = A * rstd (the row's largest |x| in units of
// its standard deviation), the tests allow
//   mean  g * A
//   rstd  g * (1 + g * r^2) * rstd
//   out   g * ((r + (1 + g * r^2) * |xhat|) * |w| + |b|)
// which is at least 8 times each bound above. r grows with a row's offset: a row of values
// near 1000 with a spread of 1 has r near 1000, and FP32 cannot even store x to better than
// eps * 1000 there, so the tolerance must grow with it.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#include "common.cuh"
#include "kernels/layernorm.cuh"
#include "layernorm_ref.hpp"
#include "testing.hpp"

constexpr int kGuard = 5;  // floats after each output that must keep their old value

static bool check(bool cond, const char* name) {
  std::printf("%-36s %s\n", name, cond ? "PASS" : "FAIL");
  return cond;
}

// Compares results with the reference under per-element tolerances; prints the largest
// error / tolerance ratio (at most 1 passes). NaN or inf in the result always fails.
static bool within(const std::vector<float>& got, const std::vector<double>& want,
                   const std::vector<double>& tol, const char* name) {
  double worst = 0.0;
  size_t bad = want.size();
  for (size_t i = 0; i < want.size(); ++i) {
    const double err = std::fabs((double)got[i] - want[i]);
    if (!std::isfinite(got[i]) || !(err <= tol[i])) {
      if (bad == want.size()) bad = i;
    } else if (tol[i] > 0.0) {
      worst = std::max(worst, err / tol[i]);
    }
  }
  if (bad == want.size()) {
    std::printf("%-36s PASS  max err/tol=%.3f\n", name, worst);
    return true;
  }
  std::printf("%-36s FAIL  first bad at %zu: got %.9g want %.9g tol %.3g\n", name, bad,
              (double)got[bad], want[bad], tol[bad]);
  return false;
}

// The kGuard floats after the first n of `got` must still equal `before`.
static bool guards_ok(const std::vector<float>& got, const std::vector<float>& before,
                      size_t n) {
  return std::memcmp(got.data() + n, before.data() + n, kGuard * sizeof(float)) == 0;
}

struct Tolerances {
  std::vector<double> out, mean, rstd;
};

static Tolerances tolerances(const std::vector<float>& x, const std::vector<float>& w,
                             const std::vector<float>& b, const LayerNormRef& ref, int64_t N,
                             int C) {
  const int k = (C + 31) / 32 + 5;
  const double g = std::ldexp(1.0, -21) * (k + 6);
  Tolerances t;
  t.out.resize((size_t)N * C);
  t.mean.resize(N);
  t.rstd.resize(N);
  for (int64_t n = 0; n < N; ++n) {
    double A = 0.0;
    for (int c = 0; c < C; ++c) A = std::max(A, (double)std::fabs(x[n * C + c]));
    const double s = ref.rstd[n];
    const double r = A * s;
    const double grow = 1.0 + g * r * r;
    t.mean[n] = g * A;
    t.rstd[n] = g * grow * s;
    for (int c = 0; c < C; ++c) {
      const double xhat = std::fabs((x[n * C + c] - ref.mean[n]) * s);
      t.out[n * C + c] = g * ((r + grow * xhat) * std::fabs(w[c]) + std::fabs(b[c]));
    }
  }
  return t;
}

// Runs layernorm_forward on x (N, C) and checks out, mean and rstd against the reference and
// the guard floats after each output. in_place: out is the buffer holding x.
static bool run_case(const std::vector<float>& x, const std::vector<float>& w,
                     const std::vector<float>& b, int64_t N, int C, float eps, bool in_place,
                     const char* label) {
  const size_t n = (size_t)N * C;
  const LayerNormRef ref = layernorm_forward_ref(x, w, b, N, C, eps);
  const Tolerances tol = tolerances(x, w, b, ref, N, C);

  // Old contents of every output buffer, so writes past the end are caught.
  auto stale = random_vector(std::max(n, (size_t)N) + kGuard, 991, -3.f, 3.f);
  DeviceBuffer<float> d_x(n + kGuard), d_w(C), d_b(C), d_out(n + kGuard);
  DeviceBuffer<float> d_mean(N + kGuard), d_rstd(N + kGuard);
  std::vector<float> x_padded(x);
  x_padded.insert(x_padded.end(), stale.begin() + n, stale.begin() + n + kGuard);
  d_x.upload(x_padded.data());
  d_w.upload(w.data());
  d_b.upload(b.data());
  d_out.upload(stale.data());
  d_mean.upload(stale.data());
  d_rstd.upload(stale.data());
  float* out = in_place ? d_x.data() : d_out.data();
  layernorm_forward(out, d_mean.data(), d_rstd.data(), d_x.data(), d_w.data(), d_b.data(), N,
                    C, eps);
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<float> got(n + kGuard), got_mean(N + kGuard), got_rstd(N + kGuard);
  CUDA_CHECK(cudaMemcpy(got.data(), out, (n + kGuard) * sizeof(float),
                        cudaMemcpyDeviceToHost));
  d_mean.download(got_mean.data());
  d_rstd.download(got_rstd.data());

  char name[96];
  std::snprintf(name, sizeof name, "%s/out", label);
  bool ok = within(got, ref.out, tol.out, name);
  std::snprintf(name, sizeof name, "%s/mean", label);
  ok &= within(got_mean, ref.mean, tol.mean, name);
  std::snprintf(name, sizeof name, "%s/rstd", label);
  ok &= within(got_rstd, ref.rstd, tol.rstd, name);
  std::snprintf(name, sizeof name, "%s/guards", label);
  ok &= check(guards_ok(got, in_place ? x_padded : stale, n) &&
                  guards_ok(got_mean, stale, N) && guards_ok(got_rstd, stale, N),
              name);
  return ok;
}

// Random rows: x = offset + scale * U(-1, 1), weight in [-2, 2], bias in [-1, 1].
static bool random_case(int64_t N, int C, float scale, float offset, uint32_t seed,
                        bool in_place, const char* label) {
  auto x = random_vector((size_t)N * C, seed, -1.f, 1.f);
  for (float& v : x) v = offset + scale * v;
  const auto w = random_vector(C, seed + 1, -2.f, 2.f);
  const auto b = random_vector(C, seed + 2, -1.f, 1.f);
  return run_case(x, w, b, N, C, 1e-5f, in_place, label);
}

int main() {
  bool ok = true;
  char label[64];

  // 1. Shapes. C on both sides of the 32-lane warp and of GPT-2's 768; N on both sides of the
  //    8 rows a block covers.
  const int Cs[] = {1, 2, 31, 32, 33, 63, 64, 65, 100, 767, 768, 769, 1000, 3072};
  const int64_t Ns[] = {1, 7, 9, 70};
  uint32_t seed = 1;
  for (int C : Cs) {
    for (int64_t N : Ns) {
      std::snprintf(label, sizeof label, "shape/N=%lld,C=%d", (long long)N, C);
      ok &= random_case(N, C, 1.f, 0.f, seed += 3, false, label);
    }
  }

  // 2. Many rows: far more rows than warps in the grid, so each warp loops over several rows.
  ok &= random_case(100000, 33, 1.f, 0.f, 500, false, "grid-stride/N=100000,C=33");
  ok &= random_case(8 * 1024, 768, 1.f, 0.f, 501, false, "gpt2/N=8192,C=768");

  // 3. Scales and offsets. A large offset is where E[x^2] - E[x]^2 would cancel; the
  //    two-pass variance keeps rstd accurate. Tiny and huge scales check that nothing
  //    underflows or overflows (squares of 1e15 are 1e30, below FLT_MAX).
  const struct { float scale, offset; const char* name; } sc[] = {
      {1.f, 100.f, "offset/100"},   {1.f, 1000.f, "offset/1000"}, {1.f, -300.f, "offset/-300"},
      {1e-3f, 0.f, "scale/1e-3"},   {1e3f, 0.f, "scale/1e3"},     {1e15f, 0.f, "scale/1e15"},
      {1e-15f, 0.f, "scale/1e-15"},
  };
  for (const auto& s : sc) {
    std::snprintf(label, sizeof label, "%s,C=769", s.name);
    ok &= random_case(37, 769, s.scale, s.offset, 700, false, label);
  }

  // 4. Constant rows: variance 0, so rstd = 1 / sqrt(eps) and out = bias (within the bound,
  //    since the FP32 mean of 768 copies of 3.7 need not be exactly 3.7).
  {
    const int64_t N = 3;
    const int C = 768;
    std::vector<float> x((size_t)N * C, 3.7f);
    for (int c = 0; c < C; ++c) x[C + c] = 0.f;      // row 1: all zeros
    for (int c = 0; c < C; ++c) x[2 * C + c] = -1e4f;  // row 2: a large constant
    const auto w = random_vector(C, 800, -2.f, 2.f);
    const auto b = random_vector(C, 801, -1.f, 1.f);
    ok &= run_case(x, w, b, N, C, 1e-5f, false, "constant-rows");
  }

  // 5. Hand-worked, bit-exact (eps = 0, every intermediate exact in FP32):
  //    row 0 = [-2, -2, 2, 2]: mean 0, var 4, rstd 0.5, xhat = [-1, -1, 1, 1]
  //    row 1 = [ 1,  3, 1, 3]: mean 2, var 1, rstd 1,   xhat = [-1, 1, -1, 1]
  //    with weight [1, 2, 3, 4] and bias [0.5, 0, 0, -0.5].
  {
    const std::vector<float> x = {-2, -2, 2, 2, 1, 3, 1, 3};
    const std::vector<float> w = {1, 2, 3, 4}, b = {0.5f, 0, 0, -0.5f};
    const std::vector<float> want = {-0.5f, -2, 3, 3.5f, -0.5f, 2, -3, 3.5f};
    const std::vector<float> want_mean = {0, 2}, want_rstd = {0.5f, 1};
    DeviceBuffer<float> d_x(8), d_w(4), d_b(4), d_out(8), d_mean(2), d_rstd(2);
    d_x.upload(x.data());
    d_w.upload(w.data());
    d_b.upload(b.data());
    layernorm_forward(d_out.data(), d_mean.data(), d_rstd.data(), d_x.data(), d_w.data(),
                      d_b.data(), 2, 4, 0.f);
    std::vector<float> got(8), got_mean(2), got_rstd(2);
    d_out.download(got.data());
    d_mean.download(got_mean.data());
    d_rstd.download(got_rstd.data());
    ok &= check(got == want && got_mean == want_mean && got_rstd == want_rstd,
                "hand-worked/bit-exact");
  }

  // 6. In place (out == x), on a row length that is not a multiple of 32.
  ok &= random_case(70, 769, 1.f, 5.f, 900, true, "in-place/N=70,C=769");

  // 7. Null mean and rstd (inference): the output is unchanged, nothing else is written.
  {
    const int64_t N = 9;
    const int C = 65;
    const auto x = random_vector((size_t)N * C, 1000);
    const auto w = random_vector(C, 1001, -2.f, 2.f);
    const auto b = random_vector(C, 1002);
    DeviceBuffer<float> d_x(N * C), d_w(C), d_b(C), d_o1(N * C), d_o2(N * C), d_m(N), d_r(N);
    d_x.upload(x.data());
    d_w.upload(w.data());
    d_b.upload(b.data());
    layernorm_forward(d_o1.data(), d_m.data(), d_r.data(), d_x.data(), d_w.data(), d_b.data(),
                      N, C);
    layernorm_forward(d_o2.data(), nullptr, nullptr, d_x.data(), d_w.data(), d_b.data(), N, C);
    std::vector<float> o1(N * C), o2(N * C);
    d_o1.download(o1.data());
    d_o2.download(o2.data());
    ok &= check(o1 == o2, "null-stats/same-output");
  }

  // 8. Determinism: the shuffle reduction has a fixed order, so two runs are bit-identical.
  {
    const int64_t N = 1000;
    const int C = 769;
    const auto x = random_vector((size_t)N * C, 1100, -4.f, 4.f);
    const auto w = random_vector(C, 1101);
    const auto b = random_vector(C, 1102);
    DeviceBuffer<float> d_x(N * C), d_w(C), d_b(C), d_o(N * C), d_m(N), d_r(N);
    d_x.upload(x.data());
    d_w.upload(w.data());
    d_b.upload(b.data());
    std::vector<float> o1(N * C), o2(N * C), m1(N), m2(N), r1(N), r2(N);
    layernorm_forward(d_o.data(), d_m.data(), d_r.data(), d_x.data(), d_w.data(), d_b.data(),
                      N, C);
    d_o.download(o1.data());
    d_m.download(m1.data());
    d_r.download(r1.data());
    layernorm_forward(d_o.data(), d_m.data(), d_r.data(), d_x.data(), d_w.data(), d_b.data(),
                      N, C);
    d_o.download(o2.data());
    d_m.download(m2.data());
    d_r.download(r2.data());
    ok &= check(o1 == o2 && m1 == m2 && r1 == r2, "deterministic/bit-identical");
  }

  // 9. N = 0 does nothing, even with null pointers.
  layernorm_forward(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0, 768);
  CUDA_CHECK(cudaDeviceSynchronize());
  ok &= check(true, "empty/N=0");

  std::printf("%s\n", ok ? "ALL PASS" : "SOME TESTS FAILED");
  return ok ? 0 : 1;
}
