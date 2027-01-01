// Tests for GELU forward and backward (plain and with a fused bias) against the double CPU
// reference in ref/gelu_ref.hpp. Sizes include 1, 255, 257 and 3,000,001 (not multiples of the
// 256-thread block); inputs reach +-12 in the random cases and +-FLT_MAX in the large cases.
//
// Tolerances. One FP32 evaluation rounds a handful of times (u, exp, 1 + e, the division, the
// final product), each by at most eps = 2^-24, and expf adds at most 2 ulp. The error in u is
// then multiplied by |2u| inside exp(-2u), so the relative error of gelu(x) is at most about
// eps * (5 + 12|u|), and of the gradient, with a few more operations, eps * (20 + 36|u|) relative
// to (|p| + |t|) * |dout|, the size of its two terms. The tests allow
//   forward   2^-21 * (1 + 2 * min(|u|, 60)) * |want|                + 1e-30
//   backward  2^-19 * (1 + 2 * min(|u|, 60)) * (|p| + |t|) * |dout|   + 1e-30
// which is (8 + 16|u|) eps and (32 + 64|u|) eps, above both bounds. |u| is capped at 60:
// beyond it e = exp(-2u) is below 1e-52 (s rounds to exactly 1) or the true value is below
// 1e-30. The 1e-30 term also covers subnormal results, which have fewer significant bits.
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#include "common.cuh"
#include "gelu_ref.hpp"
#include "kernels/gelu.cuh"
#include "kernels/matmul.cuh"
#include "testing.hpp"

constexpr int kGuard = 5;  // floats after each output that must keep their old value
constexpr double kAtol = 1e-30;
const double kFwdRel = std::ldexp(1.0, -21);
const double kBwdRel = std::ldexp(1.0, -19);

static bool check(bool cond, const char* name) {
  std::printf("%-32s %s\n", name, cond ? "PASS" : "FAIL");
  return cond;
}

static double u_factor(float v) { return 1.0 + 2.0 * std::min(std::fabs(gelu_ref_u(v)), 60.0); }

// Compares n results with the reference under per-element tolerances; prints the largest
// error / tolerance ratio (below 1 passes). NaN or inf in the result always fails.
static bool within(const std::vector<float>& got, const std::vector<double>& want,
                   const std::vector<double>& tol, const char* name) {
  double worst = 0.0;
  size_t bad = got.size();
  for (size_t i = 0; i < want.size(); ++i) {
    const double err = std::fabs((double)got[i] - want[i]);
    const double r = err / tol[i];
    if (!std::isfinite(got[i]) || !(err <= tol[i])) {
      if (bad == got.size()) bad = i;
    } else if (r > worst) {
      worst = r;
    }
  }
  if (bad == got.size()) {
    std::printf("%-32s PASS  max err/tol=%.3f\n", name, worst);
    return true;
  }
  std::printf("%-32s FAIL  first bad at %zu: got %.9g want %.9g tol %.3g\n", name, bad,
              (double)got[bad], want[bad], tol[bad]);
  return false;
}

// The kGuard floats after the first n of `got` must still equal `before`.
static bool guards_ok(const std::vector<float>& got, const std::vector<float>& before,
                      size_t n) {
  return std::memcmp(got.data() + n, before.data() + n, kGuard * sizeof(float)) == 0;
}

// Runs forward and backward on x (rows, cols) with an optional bias (empty: plain API, rows
// is then 1 and cols = n). Checks values against the reference and the guard floats.
static bool run_case(const std::vector<float>& x, const std::vector<float>& dout,
                     const std::vector<float>& bias, int64_t rows, int64_t cols,
                     const char* label) {
  const size_t n = x.size();
  std::vector<double> mag;
  const auto want_f = gelu_forward_ref(x, bias);
  const auto want_b = gelu_backward_ref(x, dout, &mag, bias);
  std::vector<double> tol_f(n), tol_b(n);
  for (size_t i = 0; i < n; ++i) {
    const float v = bias.empty() ? x[i] : x[i] + bias[i % bias.size()];
    tol_f[i] = kFwdRel * u_factor(v) * std::fabs(want_f[i]) + kAtol;
    tol_b[i] = kBwdRel * u_factor(v) * mag[i] + kAtol;
  }

  auto stale = random_vector(n + kGuard, 991, -3.f, 3.f);  // old contents of both outputs
  DeviceBuffer<float> d_x(n), d_dout(n), d_out(n + kGuard), d_dx(n + kGuard);
  DeviceBuffer<float> d_bias(bias.size());
  d_x.upload(x.data());
  d_dout.upload(dout.data());
  d_out.upload(stale.data());
  d_dx.upload(stale.data());
  if (!bias.empty()) {
    d_bias.upload(bias.data());
    gelu_bias_forward(d_out.data(), d_x.data(), d_bias.data(), rows, cols);
    gelu_bias_backward(d_dx.data(), d_x.data(), d_bias.data(), d_dout.data(), rows, cols);
  } else {
    gelu_forward(d_out.data(), d_x.data(), (int64_t)n);
    gelu_backward(d_dx.data(), d_x.data(), d_dout.data(), (int64_t)n);
  }
  std::vector<float> got_f(n + kGuard), got_b(n + kGuard);
  d_out.download(got_f.data());
  d_dx.download(got_b.data());

  char name[64];
  std::snprintf(name, sizeof name, "%s/fwd", label);
  bool ok = within(got_f, want_f, tol_f, name);
  std::snprintf(name, sizeof name, "%s/bwd", label);
  ok &= within(got_b, want_b, tol_b, name);
  std::snprintf(name, sizeof name, "%s/guards", label);
  ok &= check(guards_ok(got_f, stale, n) && guards_ok(got_b, stale, n), name);
  return ok;
}

int main() {
  bool ok = true;

  // 1. CPU only: the reference's 1 / (1 + exp(-2u)) form agrees with the plain tanh formulas
  //    on [-4, 4], where 1 + tanh(u) >= 3.5e-5 and the tanh form is accurate. In double, each
  //    form is off by a few 1e-16 times |x| * |u'| <= 10, so 1e-13 leaves a wide margin.
  {
    double worst_f = 0.0, worst_b = 0.0;
    for (int i = -4000; i <= 4000; ++i) {
      const double x = i * 1e-3;
      worst_f = std::max(worst_f, std::fabs(gelu_ref(x) - gelu_tanh_form(x)));
      worst_b = std::max(worst_b, std::fabs(gelu_grad_ref(x) - gelu_grad_tanh_form(x)));
    }
    std::printf("  identity: max |diff| fwd %.3e, bwd %.3e\n", worst_f, worst_b);
    ok &= check(worst_f <= 1e-13 && worst_b <= 1e-13, "ref/identity");
  }

  // 2. CPU only: the reference derivative matches a central difference of the reference
  //    forward, in double, on [-10, 10]. With h = 1e-4 the truncation error is at most
  //    h^2 / 6 * max|gelu'''| (about 0.78) = 1.3e-9, and rounding adds about 1e-16 * 10 / h
  //    = 1e-11, so 1e-8 is a safe bound.
  {
    const double h = 1e-4;
    double worst = 0.0;
    for (int i = -1000; i <= 1000; ++i) {
      const double x = i * 1e-2;
      const double fd = (gelu_ref(x + h) - gelu_ref(x - h)) / ((x + h) - (x - h));
      worst = std::max(worst, std::fabs(fd - gelu_grad_ref(x)));
    }
    std::printf("  finite difference: max |fd - grad| %.3e\n", worst);
    ok &= check(worst <= 1e-8, "ref/finite-diff");
  }

  // 3. Random inputs in [-12, 12]: both tails, the region where exp(-2u) overflows or
  //    underflows (|x| > 10) and the curved middle. Sizes on both sides of the 256 block.
  const int64_t sizes[] = {1, 2, 3, 255, 256, 257, 1000, 1023, 65537, 3000001};
  for (int64_t n : sizes) {
    auto x = random_vector(n, (uint32_t)(n + 11), -12.f, 12.f);
    auto dout = random_vector(n, (uint32_t)(n + 12));
    char label[48];
    std::snprintf(label, sizeof label, "random/n=%lld", (long long)n);
    ok &= run_case(x, dout, {}, 1, n, label);
  }

  // 4. Large positive and negative inputs, with dout = 1 so dx is the gradient itself.
  //    For x >= 10, exp(-2u) <= 1.4e-38, so s is exactly 1: gelu(x) must equal x bit for bit
  //    and the gradient must be exactly 1. For x <= -10, both must be finite and below 1e-30
  //    in magnitude (the true values are below 1e-36). In between, the reference decides.
  {
    const std::vector<float> xs = {10.f,  -10.f,  10.5f, -10.5f, 11.f,   -11.f,   20.f,
                                   -20.f, 1e4f,   -1e4f, 1e10f,  -1e10f, 1e19f,   -1e19f,
                                   1e20f, -1e20f, 1e30f, -1e30f, FLT_MAX, -FLT_MAX, 5.f,
                                   -5.f,  7.f,    -7.f,  9.f,    -9.f,   9.9f,    -9.9f};
    std::vector<float> ones(xs.size(), 1.f);
    ok &= run_case(xs, ones, {}, 1, (int64_t)xs.size(), "large");

    DeviceBuffer<float> d_x(xs.size()), d_one(xs.size()), d_f(xs.size()), d_g(xs.size());
    d_x.upload(xs.data());
    d_one.upload(ones.data());
    gelu_forward(d_f.data(), d_x.data(), (int64_t)xs.size());
    gelu_backward(d_g.data(), d_x.data(), d_one.data(), (int64_t)xs.size());
    std::vector<float> f(xs.size()), g(xs.size());
    d_f.download(f.data());
    d_g.download(g.data());
    bool pos = true, neg = true;
    for (size_t i = 0; i < xs.size(); ++i) {
      if (xs[i] >= 10.f) pos = pos && f[i] == xs[i] && g[i] == 1.f;
      if (xs[i] <= -10.f)
        neg = neg && std::isfinite(f[i]) && std::isfinite(g[i]) && std::fabs(f[i]) <= 1e-30f &&
              std::fabs(g[i]) <= 1e-30f;
    }
    ok &= check(pos, "large/positive is x, grad 1");
    ok &= check(neg, "large/negative is ~0, grad ~0");
  }

  // 4b. Fused bias whose FP32 sum x + bias overflows: -FLT_MAX + -FLT_MAX = -inf must give
  //     gelu 0 and gradient 0 (the limits, not NaN); FLT_MAX + FLT_MAX = +inf gives +inf
  //     (the correctly rounded value) and gradient 1. Checked directly: the reference, like
  //     the formula x * p, has no value at an infinite input.
  {
    const float xs[2] = {-FLT_MAX, FLT_MAX}, bs[2] = {-FLT_MAX, FLT_MAX}, ones[2] = {1.f, 1.f};
    DeviceBuffer<float> d_x(2), d_b(2), d_one(2), d_f(2), d_g(2);
    d_x.upload(xs);
    d_b.upload(bs);
    d_one.upload(ones);
    gelu_bias_forward(d_f.data(), d_x.data(), d_b.data(), 1, 2);
    gelu_bias_backward(d_g.data(), d_x.data(), d_b.data(), d_one.data(), 1, 2);
    float f[2], g[2];
    d_f.download(f);
    d_g.download(g);
    ok &= check(f[0] == 0.f && g[0] == 0.f && std::isinf(f[1]) && f[1] > 0.f && g[1] == 1.f,
                "bias/overflow to +-inf");

    // A NaN input must stay NaN in both passes, so a diverged run is not hidden.
    const float nan = std::nanf("");
    DeviceBuffer<float> d_n(1);
    d_n.upload(&nan);
    gelu_forward(d_f.data(), d_n.data(), 1);
    gelu_backward(d_g.data(), d_n.data(), d_one.data(), 1);
    d_f.download(f);
    d_g.download(g);
    ok &= check(std::isnan(f[0]) && std::isnan(g[0]), "nan/stays nan");
  }

  // 5. Known values: gelu(0) = 0 and gelu'(0) = 1/2 exactly (u = 0, exp(0) = 1, s = 1/2).
  {
    const float zero = 0.f, one = 1.f;
    DeviceBuffer<float> d_x(1), d_one(1), d_f(1), d_g(1);
    d_x.upload(&zero);
    d_one.upload(&one);
    gelu_forward(d_f.data(), d_x.data(), 1);
    gelu_backward(d_g.data(), d_x.data(), d_one.data(), 1);
    float f = -1.f, g = -1.f;
    d_f.download(&f);
    d_g.download(&g);
    ok &= check(f == 0.f && g == 0.5f, "known/x=0");
  }

  // 6. Fused bias on (rows, cols) shapes, including cols = 1, rows = 1 and GPT-2 small's
  //    MLP width 3072. The FP32 sum x + bias is rounded once on both sides, so the reference
  //    sees exactly the value the kernel sees.
  {
    const int64_t shapes[][2] = {{1, 1}, {3, 5}, {37, 53}, {1000, 1}, {1, 1000},
                                 {257, 255}, {64, 3072}};
    for (const auto& s : shapes) {
      const int64_t rows = s[0], cols = s[1], n = rows * cols;
      auto x = random_vector(n, (uint32_t)(n + 21), -8.f, 8.f);
      auto dout = random_vector(n, (uint32_t)(n + 22));
      auto bias = random_vector(cols, (uint32_t)(cols + 23), -2.f, 2.f);
      char label[48];
      std::snprintf(label, sizeof label, "bias/%lldx%lld", (long long)rows, (long long)cols);
      ok &= run_case(x, dout, bias, rows, cols, label);
    }
  }

  // 7. Bias gradient: the column sum of gelu_bias_backward's dx, by matmul_bias_backward.
  //    Bound: the sum of the per-element dx tolerances, plus gamma(rows + 1) times the sum of
  //    |dx| for the FP32 additions in any order (gamma(j) = j eps / (1 - j eps)).
  {
    const int64_t rows = 129, cols = 77, n = rows * cols;
    auto x = random_vector(n, 31, -6.f, 6.f);
    auto dout = random_vector(n, 32);
    auto bias = random_vector(cols, 33, -2.f, 2.f);
    std::vector<double> mag;
    const auto want_dx = gelu_backward_ref(x, dout, &mag, bias);
    std::vector<double> want(cols, 0.0), tol(cols, 0.0), abs_sum(cols, 0.0);
    for (int64_t i = 0; i < n; ++i) {
      const int64_t c = i % cols;
      const float v = x[i] + bias[c];
      want[c] += want_dx[i];
      abs_sum[c] += std::fabs(want_dx[i]);
      tol[c] += kBwdRel * u_factor(v) * mag[i] + kAtol;
    }
    const double eps = std::ldexp(1.0, -24);
    const double gamma = (rows + 1) * eps / (1.0 - (rows + 1) * eps);
    for (int64_t c = 0; c < cols; ++c) tol[c] += gamma * abs_sum[c] + kAtol;

    DeviceBuffer<float> d_x(n), d_dout(n), d_bias(cols), d_dx(n), d_dbias(cols);
    d_x.upload(x.data());
    d_dout.upload(dout.data());
    d_bias.upload(bias.data());
    gelu_bias_backward(d_dx.data(), d_x.data(), d_bias.data(), d_dout.data(), rows, cols);
    matmul_bias_backward(d_dbias.data(), d_dx.data(), (int)rows, (int)cols);
    std::vector<float> got(cols);
    d_dbias.download(got.data());
    ok &= within(got, want, tol, "bias/dbias column sum");
  }

  // 8. In place: out = x for the forward; dx = dout and dx = x for the backward.
  {
    const int64_t n = 1027;
    auto x = random_vector(n, 41, -6.f, 6.f);
    auto dout = random_vector(n, 42);
    std::vector<double> mag;
    const auto want_f = gelu_forward_ref(x);
    const auto want_b = gelu_backward_ref(x, dout, &mag);
    std::vector<double> tol_f(n), tol_b(n);
    for (int64_t i = 0; i < n; ++i) {
      tol_f[i] = kFwdRel * u_factor(x[i]) * std::fabs(want_f[i]) + kAtol;
      tol_b[i] = kBwdRel * u_factor(x[i]) * mag[i] + kAtol;
    }
    DeviceBuffer<float> d_a(n), d_b(n), d_c(n);
    std::vector<float> got(n);

    d_a.upload(x.data());
    gelu_forward(d_a.data(), d_a.data(), n);  // out = x
    d_a.download(got.data());
    ok &= within(got, want_f, tol_f, "inplace/fwd out=x");

    d_a.upload(x.data());
    d_b.upload(dout.data());
    gelu_backward(d_b.data(), d_a.data(), d_b.data(), n);  // dx = dout
    d_b.download(got.data());
    ok &= within(got, want_b, tol_b, "inplace/bwd dx=dout");

    d_c.upload(dout.data());
    gelu_backward(d_a.data(), d_a.data(), d_c.data(), n);  // dx = x
    d_a.download(got.data());
    ok &= within(got, want_b, tol_b, "inplace/bwd dx=x");
  }

  // 9. Empty sizes: no launch, no pointer use (null pointers are fine), no error.
  {
    gelu_forward(nullptr, nullptr, 0);
    gelu_backward(nullptr, nullptr, nullptr, 0);
    gelu_bias_forward(nullptr, nullptr, nullptr, 0, 768);
    gelu_bias_backward(nullptr, nullptr, nullptr, nullptr, 16, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    ok &= check(cudaGetLastError() == cudaSuccess, "empty/n=0");
  }

  std::printf("%s\n", ok ? "ALL PASS" : "SOME TESTS FAILED");
  return ok ? 0 : 1;
}
