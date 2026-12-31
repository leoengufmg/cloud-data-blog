// GELU benchmark at the size of GPT-2 small's MLP activation: B = 8, T = 1024 tokens and
// 4 * C = 3072 features, n = 25,165,824 floats (100.7 MB per array).
// Times forward, backward and the fused-bias versions, and reports effective GB/s: GELU does a
// few dozen FLOPs per element, so on current GPUs it should be limited by memory, not math.
// Every kernel is checked against the CPU reference on a 1,048,576-element prefix first
// (same tolerances as tests/test_gelu.cu).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>
#include "bench.hpp"
#include "common.cuh"
#include "gelu_ref.hpp"
#include "kernels/gelu.cuh"
#include "testing.hpp"

// Largest error / tolerance over the check prefix; below 1 passes. NaN or inf fails.
static bool check_close(const std::vector<float>& got, const std::vector<double>& want,
                        const std::vector<double>& tol, const char* name) {
  double worst = 0.0;
  bool ok = true;
  for (size_t i = 0; i < want.size(); ++i) {
    const double err = std::fabs((double)got[i] - want[i]);
    if (!std::isfinite(got[i]) || !(err <= tol[i])) ok = false;
    else worst = std::max(worst, err / tol[i]);
  }
  std::printf("%-28s %s  max err/tol=%.3f\n", name, ok ? "PASS" : "FAIL", worst);
  return ok;
}

int main() {
  const int64_t rows = 8LL * 1024, cols = 3072, n = rows * cols;
  const int64_t m = 1 << 20;  // checked prefix: 341 full rows and part of the next

  int dev = 0;
  cudaDeviceProp prop;
  CUDA_CHECK(cudaGetDevice(&dev));
  CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
  std::printf("device: %s (sm_%d%d), theoretical peak bandwidth ~%.0f GB/s\n", prop.name,
              prop.major, prop.minor, peak_bandwidth_gbs(dev));

  // Pre-activations of a trained MLP are mostly within a few units of 0; [-6, 6] covers that
  // range and both tails.
  auto x = random_vector(n, 1, -6.f, 6.f);
  auto dout = random_vector(n, 2);
  auto bias = random_vector(cols, 3, -1.f, 1.f);
  DeviceBuffer<float> d_x(n), d_dout(n), d_bias(cols), d_out(n);
  d_x.upload(x.data());
  d_dout.upload(dout.data());
  d_bias.upload(bias.data());

  // Reference on the prefix, with the tolerances of the test.
  std::vector<float> xp(x.begin(), x.begin() + m), dp(dout.begin(), dout.begin() + m);
  std::vector<double> mag, mag_b;
  const auto want_f = gelu_forward_ref(xp), want_fb = gelu_forward_ref(xp, bias);
  const auto want_b = gelu_backward_ref(xp, dp, &mag);
  const auto want_bb = gelu_backward_ref(xp, dp, &mag_b, bias);
  std::vector<double> tol_f(m), tol_fb(m), tol_b(m), tol_bb(m);
  for (int64_t i = 0; i < m; ++i) {
    const float vb = xp[i] + bias[i % cols];
    const double fx = 1.0 + 2.0 * std::min(std::fabs(gelu_ref_u(xp[i])), 60.0);
    const double fb = 1.0 + 2.0 * std::min(std::fabs(gelu_ref_u(vb)), 60.0);
    tol_f[i] = std::ldexp(1.0, -21) * fx * std::fabs(want_f[i]) + 1e-30;
    tol_fb[i] = std::ldexp(1.0, -21) * fb * std::fabs(want_fb[i]) + 1e-30;
    tol_b[i] = std::ldexp(1.0, -19) * fx * mag[i] + 1e-30;
    tol_bb[i] = std::ldexp(1.0, -19) * fb * mag_b[i] + 1e-30;
  }

  struct Case {
    const char* name;
    void (*run)(float*, const float*, const float*, const float*, int64_t, int64_t);
    const std::vector<double>* want;
    const std::vector<double>* tol;
    double bytes;  // compulsory traffic: arrays read + written (the bias is 12 KB, ignored)
  };
  const Case cases[] = {
      {"gelu fwd",
       [](float* o, const float* x, const float*, const float*, int64_t r, int64_t c) {
         gelu_forward(o, x, r * c);
       },
       &want_f, &tol_f, 8.0 * n},
      {"gelu+bias fwd",
       [](float* o, const float* x, const float* b, const float*, int64_t r, int64_t c) {
         gelu_bias_forward(o, x, b, r, c);
       },
       &want_fb, &tol_fb, 8.0 * n},
      {"gelu bwd",
       [](float* o, const float* x, const float*, const float* d, int64_t r, int64_t c) {
         gelu_backward(o, x, d, r * c);
       },
       &want_b, &tol_b, 12.0 * n},
      {"gelu+bias bwd",
       [](float* o, const float* x, const float* b, const float* d, int64_t r, int64_t c) {
         gelu_bias_backward(o, x, b, d, r, c);
       },
       &want_bb, &tol_bb, 12.0 * n},
  };

  // 1. Correctness first.
  bool ok = true;
  std::vector<float> got(m);
  for (const Case& c : cases) {
    c.run(d_out.data(), d_x.data(), d_bias.data(), d_dout.data(), rows, cols);
    CUDA_CHECK(cudaMemcpy(got.data(), d_out.data(), m * sizeof(float), cudaMemcpyDeviceToHost));
    char label[48];
    std::snprintf(label, sizeof label, "check/%s", c.name);
    ok &= check_close(got, *c.want, *c.tol, label);
  }
  if (!ok) {
    std::printf("CHECKS FAILED: not timing wrong kernels\n");
    return 1;
  }

  // 2. Timing. FLOPs are left out ("-"): expf is not a fixed number of FLOPs, and GB/s is the
  //    number to compare with the peak on the first line.
  print_bench_header();
  for (const Case& c : cases) {
    auto r = bench_median([&] {
      c.run(d_out.data(), d_x.data(), d_bias.data(), d_dout.data(), rows, cols);
    });
    print_bench(c.name, r, c.bytes, 0.0);
  }
  return 0;
}
