// Element-wise benchmark at the size of one GPT-2 small activation (B = 8, T = 1024, C = 768):
// scalar vs float4 paths of add, scale and residual add, plus add on pointers offset by one
// float, where Auto must fall back to the scalar path.
// Every kernel is checked against the CPU reference (bit-exact) before it is timed.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <vector>
#include "bench.hpp"
#include "common.cuh"
#include "elementwise_ref.hpp"
#include "kernels/elementwise.cuh"
#include "testing.hpp"

constexpr float kS = 0.1f;

static bool same_bits(const std::vector<float>& got, const std::vector<float>& want,
                      const char* name) {
  bool ok = std::memcmp(got.data(), want.data(), got.size() * sizeof(float)) == 0;
  std::printf("%-28s %s\n", name, ok ? "PASS" : "FAIL");
  return ok;
}

int main() {
  const int64_t n = 8LL * 1024 * 768;  // 6,291,456 floats, 25.2 MB per array

  int dev = 0;
  cudaDeviceProp prop;
  CUDA_CHECK(cudaGetDevice(&dev));
  CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
  std::printf("device: %s (sm_%d%d), theoretical peak bandwidth ~%.0f GB/s\n", prop.name,
              prop.major, prop.minor, peak_bandwidth_gbs(dev));

  // One spare float per buffer for the "offset by one" case.
  auto a = random_vector(n + 1, 1), b = random_vector(n + 1, 2);
  DeviceBuffer<float> d_a(n + 1), d_b(n + 1), d_out(n + 1);
  d_a.upload(a.data());
  d_b.upload(b.data());
  std::vector<float> va(a.begin(), a.begin() + n), vb(b.begin(), b.begin() + n);
  std::vector<float> va1(a.begin() + 1, a.end()), vb1(b.begin() + 1, b.end());

  using Path = ElementwisePath;
  struct Case {
    const char* name;
    std::function<void()> run;     // the kernel call that is checked, then timed
    std::vector<float> want;       // expected contents of the result
    float* result;                 // where the result lands (n floats)
    double bytes;                  // compulsory traffic: inputs read + output written
  };
  auto resid_want = va;
  residual_add_ref(resid_want, vb);
  std::vector<Case> cases = {
      {"add scalar", [&] { elementwise_add(d_out.data(), d_a.data(), d_b.data(), n, Path::Scalar); },
       add_ref(va, vb), d_out.data(), 12.0 * n},
      {"add vec4", [&] { elementwise_add(d_out.data(), d_a.data(), d_b.data(), n, Path::Vec4); },
       add_ref(va, vb), d_out.data(), 12.0 * n},
      {"add auto +1", [&] {  // pointers 4 bytes past an aligned address: scalar fallback
         elementwise_add(d_out.data() + 1, d_a.data() + 1, d_b.data() + 1, n, Path::Auto);
       },
       add_ref(va1, vb1), d_out.data() + 1, 12.0 * n},
      {"scale scalar", [&] { elementwise_scale(d_out.data(), d_a.data(), kS, n, Path::Scalar); },
       scale_ref(va, kS), d_out.data(), 8.0 * n},
      {"scale vec4", [&] { elementwise_scale(d_out.data(), d_a.data(), kS, n, Path::Vec4); },
       scale_ref(va, kS), d_out.data(), 8.0 * n},
      // Residual writes into x = d_out, which is reset from a before its check.
      {"resid scalar", [&] { residual_add(d_out.data(), d_b.data(), n, Path::Scalar); },
       resid_want, d_out.data(), 12.0 * n},
      {"resid vec4", [&] { residual_add(d_out.data(), d_b.data(), n, Path::Vec4); },
       resid_want, d_out.data(), 12.0 * n},
  };

  // 1. Correctness first. Each output is one rounded FP32 op, so the match must be exact.
  bool ok = true;
  std::vector<float> got(n);
  for (Case& c : cases) {
    if (std::strncmp(c.name, "resid", 5) == 0) d_out.upload(a.data());  // x starts as a
    c.run();
    CUDA_CHECK(cudaMemcpy(got.data(), c.result, n * sizeof(float), cudaMemcpyDeviceToHost));
    char label[48];
    std::snprintf(label, sizeof label, "check/%s", c.name);
    ok &= same_bits(got, c.want, label);
  }
  if (!ok) {
    std::printf("CHECKS FAILED: not timing wrong kernels\n");
    return 1;
  }

  // 2. Timing. Residual keeps adding b into d_out across runs: values grow by at most 1 per
  //    run, which does not change the work. One FP32 op per element: FLOPs = n.
  print_bench_header();
  for (Case& c : cases) print_bench(c.name, bench_median(c.run), c.bytes, (double)n);
  return 0;
}
