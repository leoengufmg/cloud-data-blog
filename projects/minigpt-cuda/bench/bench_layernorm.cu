// LayerNorm forward benchmark at GPT-2's activation shapes: N = B * T = 8 * 1024 rows and
// C = 768, 1024 and 1600 channels (the widths of GPT-2 small, medium and XL).
// Reports effective GB/s from the compulsory traffic: read x once, write out once, read weight
// and bias, write mean and rstd. The kernel reads each row three times (mean, variance,
// output); a row is 3 to 6.4 KB, so the second and third reads should mostly hit the cache,
// and GB/s close to the peak on the first line means they did.
// Every shape is checked against the CPU reference first (same tolerances as
// tests/test_layernorm.cu).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>
#include "bench.hpp"
#include "common.cuh"
#include "kernels/layernorm.cuh"
#include "layernorm_ref.hpp"
#include "testing.hpp"

// Largest error / tolerance over all outputs (tolerances as in tests/test_layernorm.cu); at
// most 1 passes. NaN or inf fails.
static bool check_layernorm(const std::vector<float>& x, const std::vector<float>& w,
                            const std::vector<float>& b, const std::vector<float>& got,
                            const std::vector<float>& got_mean,
                            const std::vector<float>& got_rstd, int64_t N, int C,
                            const char* name) {
  const LayerNormRef ref = layernorm_forward_ref(x, w, b, N, C, 1e-5f);
  const double g = std::ldexp(1.0, -21) * ((C + 31) / 32 + 11);
  double worst = 0.0;
  bool ok = true;
  auto add = [&](float v, double want, double tol) {
    const double err = std::fabs((double)v - want);
    if (!std::isfinite(v) || !(err <= tol)) ok = false;
    else if (tol > 0.0) worst = std::max(worst, err / tol);
  };
  for (int64_t n = 0; n < N; ++n) {
    double A = 0.0;
    for (int c = 0; c < C; ++c) A = std::max(A, (double)std::fabs(x[n * C + c]));
    const double s = ref.rstd[n], r = A * s, grow = 1.0 + g * r * r;
    add(got_mean[n], ref.mean[n], g * A);
    add(got_rstd[n], s, g * grow * s);
    for (int c = 0; c < C; ++c) {
      const double xhat = std::fabs((x[n * C + c] - ref.mean[n]) * s);
      add(got[n * C + c], ref.out[n * C + c],
          g * ((r + grow * xhat) * std::fabs(w[c]) + std::fabs(b[c])));
    }
  }
  std::printf("%-28s %s  max err/tol=%.3f\n", name, ok ? "PASS" : "FAIL", worst);
  return ok;
}

int main() {
  const int64_t N = 8LL * 1024;
  const int widths[] = {768, 1024, 1600};

  int dev = 0;
  cudaDeviceProp prop;
  CUDA_CHECK(cudaGetDevice(&dev));
  CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
  std::printf("device: %s (sm_%d%d), theoretical peak bandwidth ~%.0f GB/s\n", prop.name,
              prop.major, prop.minor, peak_bandwidth_gbs(dev));

  struct Shape {
    int C;
    DeviceBuffer<float> x, w, b, out, mean, rstd;
  };
  std::vector<Shape> shapes;
  shapes.reserve(sizeof widths / sizeof widths[0]);
  bool ok = true;
  for (int C : widths) {
    // Residual-stream activations: centered near 0 with a per-row offset, like real ones.
    auto x = random_vector((size_t)N * C, 10 + C, -2.f, 2.f);
    const auto offs = random_vector(N, 20 + C, -1.f, 1.f);
    for (int64_t n = 0; n < N; ++n)
      for (int c = 0; c < C; ++c) x[n * C + c] += offs[n];
    const auto w = random_vector(C, 30 + C, 0.5f, 1.5f);
    const auto b = random_vector(C, 40 + C, -0.1f, 0.1f);
    Shape s{C, DeviceBuffer<float>(N * C), DeviceBuffer<float>(C), DeviceBuffer<float>(C),
            DeviceBuffer<float>(N * C), DeviceBuffer<float>(N), DeviceBuffer<float>(N)};
    s.x.upload(x.data());
    s.w.upload(w.data());
    s.b.upload(b.data());

    // 1. Correctness first.
    layernorm_forward(s.out.data(), s.mean.data(), s.rstd.data(), s.x.data(), s.w.data(),
                      s.b.data(), N, C);
    std::vector<float> got((size_t)N * C), got_mean(N), got_rstd(N);
    s.out.download(got.data());
    s.mean.download(got_mean.data());
    s.rstd.download(got_rstd.data());
    char label[48];
    std::snprintf(label, sizeof label, "check/layernorm C=%d", C);
    ok &= check_layernorm(x, w, b, got, got_mean, got_rstd, N, C, label);
    shapes.push_back(std::move(s));
  }
  if (!ok) {
    std::printf("CHECKS FAILED: not timing wrong kernels\n");
    return 1;
  }

  // 2. Timing. FLOPs are left out ("-"): LayerNorm does about 8 per element and is limited by
  //    memory, so GB/s is the number to compare with the peak on the first line.
  print_bench_header();
  for (Shape& s : shapes) {
    auto r = bench_median([&] {
      layernorm_forward(s.out.data(), s.mean.data(), s.rstd.data(), s.x.data(), s.w.data(),
                        s.b.data(), N, s.C);
    });
    const double bytes = 4.0 * (2.0 * N * s.C + 2.0 * s.C + 2.0 * N);
    char name[32];
    std::snprintf(name, sizeof name, "layernorm C=%d", s.C);
    print_bench(name, r, bytes, 0.0);
  }
  return 0;
}
