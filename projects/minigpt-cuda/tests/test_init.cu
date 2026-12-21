// Tests for random initialization: GPU vs CPU reference, determinism per seed,
// mean/std on 1M samples, independence from the element count, and strided views.
#include <cmath>
#include <vector>
#include "common.cuh"
#include "init_ref.hpp"
#include "kernels/init.cuh"
#include "kernels/tensor_ops.cuh"
#include "tensor.cuh"
#include "testing.hpp"

// GPU vs CPU tolerances. Both sides compute the same FP32 formulas from identical bits,
// so differences come only from rounding:
// - uniform: lo + (hi - lo) * u may be fused into one FMA on the GPU -> 1e-6 covers a few ulp.
// - normal: CUDA logf (1 ulp) and sinf/cosf (2 ulp) differ from the host libm by a few ulp;
//   scaled by r <= 5.77 that is about 1e-6 absolute, so 1e-5 leaves a wide margin.
constexpr float kUniformTol = 1e-6f;
constexpr float kNormalTol = 1e-5f;

static bool check(bool cond, const char* name) {
  std::printf("%-28s %s\n", name, cond ? "PASS" : "FAIL");
  return cond;
}

static std::vector<float> download(DeviceBuffer<float>& buf) {
  std::vector<float> v(buf.size());
  buf.download(v.data());
  return v;
}

// Checks sample mean and standard deviation (accumulated in double) against the targets.
// With N = 1M the standard error of the mean is sigma / 1000, so tol = 0.005 * sigma is
// 5 standard errors (and at least 7 for the std). Seeds are fixed, so the test is deterministic.
static bool check_stats(const std::vector<float>& v, double want_mean, double want_std,
                        const char* name) {
  double sum = 0.0, sq = 0.0;
  for (float x : v) sum += x;
  double mean = sum / v.size();
  for (float x : v) sq += (x - mean) * (x - mean);
  double sd = std::sqrt(sq / (v.size() - 1));
  double tol = 0.005 * want_std;
  bool ok = std::fabs(mean - want_mean) <= tol && std::fabs(sd - want_std) <= tol;
  std::printf("%-28s %s  mean=%.5f (want %.5f)  std=%.5f (want %.5f)  tol=%.1e\n", name,
              ok ? "PASS" : "FAIL", mean, want_mean, sd, want_std, tol);
  return ok;
}

int main() {
  bool ok = true;
  const int64_t N = 1000003;  // ~1M samples, odd and not a multiple of the 256-thread block
  DeviceBuffer<float> d(N), d2(N);
  Tensor t = make_tensor(d, {N});
  Tensor t2 = make_tensor(d2, {N});

  // 1. Bits and formulas match the sequential CPU generator.
  init_uniform(t, 42, -0.1f, 0.3f);
  ok &= all_close(download(d), uniform_ref(N, 42, -0.1f, 0.3f), kUniformTol, kUniformTol,
                  "uniform/matches ref");
  init_normal(t, 42, 0.f, 1.f);
  ok &= all_close(download(d), normal_ref(N, 42, 0.f, 1.f), kNormalTol, kNormalTol,
                  "normal/matches ref");

  // 2. Determinism: same seed -> identical bits; different seed -> different values.
  init_normal(t, 7, 0.f, 1.f);
  init_normal(t2, 7, 0.f, 1.f);
  auto a = download(d), b = download(d2);
  ok &= all_close(b, a, 0.f, 0.f, "seed/same seed bitwise");
  init_normal(t2, 8, 0.f, 1.f);
  b = download(d2);
  int64_t equal = 0;
  for (int64_t i = 0; i < N; ++i) equal += (a[i] == b[i]);
  ok &= check(equal < N / 1000, "seed/different seeds differ");

  // 3. Statistics on 1M samples. U(-1, 1) has std 1/sqrt(3); also checks the range.
  init_uniform(t, 1, -1.f, 1.f);
  a = download(d);
  ok &= check_stats(a, 0.0, 1.0 / std::sqrt(3.0), "stats/uniform(-1,1)");
  bool in_range = true;
  for (float x : a) in_range &= (x >= -1.f && x <= 1.f);
  ok &= check(in_range, "stats/uniform in range");
  init_normal(t, 2, 0.f, 1.f);
  a = download(d);
  ok &= check_stats(a, 0.0, 1.0, "stats/normal(0,1)");
  bool finite = true;
  for (float x : a) finite &= std::isfinite(x);
  ok &= check(finite, "stats/normal finite");
  init_normal(t, 3, 0.5f, 0.02f);  // GPT-2 weight scale, shifted mean
  ok &= check_stats(download(d), 0.5, 0.02, "stats/normal(0.5,0.02)");

  // 4. Counter-based: element i does not depend on how many elements are written.
  // 1001 is odd, so the short tensor ends in the middle of a Box-Muller pair.
  DeviceBuffer<float> ds(1001);
  init_normal(t, 11, 0.f, 1.f);
  init_normal(make_tensor(ds, {1001}), 11, 0.f, 1.f);
  a = download(d);
  ok &= all_close(download(ds), std::vector<float>(a.begin(), a.begin() + 1001), 0.f, 0.f,
                  "counter/prefix independent");

  // 5. Edge sizes: a single element, and one past a block boundary.
  for (int64_t n : {1, 257}) {
    DeviceBuffer<float> de(n);
    init_uniform(make_tensor(de, {n}), 5, -2.f, 2.f);
    ok &= all_close(download(de), uniform_ref(n, 5, -2.f, 2.f), kUniformTol, kUniformTol,
                    n == 1 ? "edge/uniform n=1" : "edge/uniform n=257");
    init_normal(make_tensor(de, {n}), 5, 0.f, 1.f);
    ok &= all_close(download(de), normal_ref(n, 5, 0.f, 1.f), kNormalTol, kNormalTol,
                    n == 1 ? "edge/normal n=1" : "edge/normal n=257");
  }

  // 6. Strided view: values follow the view's logical order, not memory order.
  const int64_t B = 3, T = 37, C = 11;  // 1221 elements
  DeviceBuffer<float> dv(B * T * C);
  Tensor tv = transpose(make_tensor(dv, {B, T, C}), 0, 2);  // (11, 37, 3), non-contiguous
  init_normal(tv, 9, 0.f, 1.f);
  std::vector<float> got(B * T * C);
  tensor_download(tv, got.data());
  ok &= all_close(got, normal_ref(B * T * C, 9, 0.f, 1.f), kNormalTol, kNormalTol,
                  "view/transpose normal");

  std::printf("%s\n", ok ? "ALL PASS" : "SOME TESTS FAILED");
  return ok ? 0 : 1;
}
