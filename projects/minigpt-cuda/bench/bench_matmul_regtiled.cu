// Tiled vs register-tiled matmul at the four linear-layer shapes of a GPT-2 small block, for a
// batch of B = 8 sequences of T = 1024 tokens (M = 8,192 rows):
//   qkv        (M, 768)  · (768, 2304)   attention input projection
//   attn proj  (M, 768)  · (768, 768)    attention output projection
//   mlp fc     (M, 768)  · (768, 3072)   MLP expansion
//   mlp proj   (M, 3072) · (3072, 768)   MLP contraction
// Kernels timed, all without bias (cuBLAS SGEMM has no bias term; the bias is under 0.07% of
// the FLOPs anyway), so every row does exactly the same work, FLOPs = 2 * M * K * N:
//   tiled       MatmulKernel::Tiled (Day 9)
//   reg         MatmulKernel::RegTiled with float4 tile loads (K and N are multiples of 4)
//   reg-scalar  MatmulKernel::RegTiled on a copy of b shifted by one float: same math, but the
//               misaligned pointer forces the scalar-load path, isolating what float4 buys
//   cublas      cublasSgemm, only when built with -DMINIGPT_WITH_CUBLAS=ON (see CMakeLists.txt)
// Every kernel is checked on the same 8 whole rows of out before anything is timed, with the
// gamma(K + 2) * s bound of tests/test_matmul_regtiled.cu (it holds for any summation order,
// so it applies to cuBLAS too).
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>
#include "bench.hpp"
#include "common.cuh"
#include "kernels/matmul.cuh"
#include "matmul_ref.hpp"
#include "testing.hpp"

#ifdef MINIGPT_WITH_CUBLAS
#include <cublas_v2.h>
#define CUBLAS_CHECK(call)                                                          \
  do {                                                                              \
    cublasStatus_t st_ = (call);                                                    \
    if (st_ != CUBLAS_STATUS_SUCCESS) {                                             \
      std::fprintf(stderr, "cuBLAS error %d at %s:%d\n", (int)st_, __FILE__, __LINE__); \
      std::exit(EXIT_FAILURE);                                                      \
    }                                                                               \
  } while (0)

// Row-major out (M, N) = a (M, K) · b (K, N). cuBLAS is column-major, and a row-major matrix
// read as column-major is its transpose. So ask for out^T (N, M) = b^T (N, K) · a^T (K, M):
// the same memory, no copies, no transpose flags.
static void cublas_matmul(cublasHandle_t h, float* out, const float* a, const float* b, int M,
                          int K, int N) {
  const float alpha = 1.f, beta = 0.f;
  CUBLAS_CHECK(cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha, b, N, a, K, &beta, out,
                           N));
}
#endif

struct Shape {
  const char* name;
  int K, N;
};

struct Case {
  Shape shape;
  DeviceBuffer<float> a, b, b_shifted, out;  // b_shifted holds b starting at element 1
};

enum Kind { kTiled, kReg, kRegScalar, kCublas, kKinds };
static const char* kKindNames[kKinds] = {"tiled", "reg", "reg-scalar", "cublas"};

int main() {
  const int M = 8 * 1024;
  const Shape shapes[] = {{"qkv", 768, 2304}, {"attn proj", 768, 768}, {"mlp fc", 768, 3072},
                          {"mlp proj", 3072, 768}};

  int dev = 0;
  cudaDeviceProp prop;
  CUDA_CHECK(cudaGetDevice(&dev));
  CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
  std::printf("device: %s (sm_%d%d), %d SMs; compare GFLOP/s with its FP32 peak (datasheet)\n",
              prop.name, prop.major, prop.minor, prop.multiProcessorCount);

  bool have_cublas = false;
#ifdef MINIGPT_WITH_CUBLAS
  cublasHandle_t handle;
  CUBLAS_CHECK(cublasCreate(&handle));
  CUBLAS_CHECK(cublasSetMathMode(handle, CUBLAS_DEFAULT_MATH));  // plain FP32, no TF32
  have_cublas = true;
#endif
  std::printf("cuBLAS baseline: %s\n",
              have_cublas ? "on" : "off (rebuild with -DMINIGPT_WITH_CUBLAS=ON to add it)");

  // Runs one kernel kind on case c, writing c.out.
  auto run = [&](Kind kind, Case& c) {
    const int K = c.shape.K, N = c.shape.N;
    switch (kind) {
      case kTiled:
        matmul_forward(c.out.data(), c.a.data(), c.b.data(), nullptr, M, K, N,
                       MatmulKernel::Tiled);
        break;
      case kReg:
        matmul_forward(c.out.data(), c.a.data(), c.b.data(), nullptr, M, K, N,
                       MatmulKernel::RegTiled);
        break;
      case kRegScalar:
        matmul_forward(c.out.data(), c.a.data(), c.b_shifted.data() + 1, nullptr, M, K, N,
                       MatmulKernel::RegTiled);
        break;
      case kCublas:
#ifdef MINIGPT_WITH_CUBLAS
        cublas_matmul(handle, c.out.data(), c.a.data(), c.b.data(), M, K, N);
#endif
        break;
      default:
        break;
    }
  };

  // Rows checked: first and last, both sides of a 64-row block edge, the middle.
  const int rows[] = {0, 1, 63, 64, M / 3, M / 2, M - 65, M - 1};
  const double u = std::ldexp(1.0, -24);
  std::vector<Case> cases;
  bool ok = true;
  uint32_t seed = 1;

  // 1. Correctness first, for every kernel on the same inputs.
  for (const Shape& sh : shapes) {
    const int K = sh.K, N = sh.N;
    auto a = random_vector((size_t)M * K, seed++);
    auto b = random_vector((size_t)K * N, seed++);
    Case c{sh, DeviceBuffer<float>(a.size()), DeviceBuffer<float>(b.size()),
           DeviceBuffer<float>(b.size() + 1), DeviceBuffer<float>((size_t)M * N)};
    c.a.upload(a.data());
    c.b.upload(b.data());
    CUDA_CHECK(cudaMemcpy(c.b_shifted.data() + 1, b.data(), b.size() * sizeof(float),
                          cudaMemcpyHostToDevice));
    if (!matmul_regtiled_vector_loads(c.a.data(), c.b.data(), K, N) ||
        matmul_regtiled_vector_loads(c.a.data(), c.b_shifted.data() + 1, K, N)) {
      std::printf("check/%-24s FAIL  load paths are not the ones this bench means to time\n",
                  sh.name);
      ok = false;
    }
    const double gamma = (K + 2) * u / (1.0 - (K + 2) * u);

    for (int kind = 0; kind < kKinds; ++kind) {
      if (kind == kCublas && !have_cublas) continue;
      c.out.zero();  // so a kernel that writes nothing cannot pass on another one's output
      run((Kind)kind, c);
      CUDA_CHECK(cudaDeviceSynchronize());
      bool good = true;
      std::vector<float> got(N);
      for (int m : rows) {
        CUDA_CHECK(cudaMemcpy(got.data(), c.out.data() + (size_t)m * N, N * sizeof(float),
                              cudaMemcpyDeviceToHost));
        std::vector<float> a_row(a.begin() + (size_t)m * K, a.begin() + (size_t)(m + 1) * K);
        auto want = matmul_forward_ref(a_row, b, {}, 1, K, N);
        auto s = matmul_abs_sum_ref(a_row, b, {}, 1, K, N);
        for (int n = 0; n < N; ++n)
          good = good && std::fabs((double)got[n] - want[n]) <= gamma * s[n];
      }
      std::printf("check/%s/%-12s %s\n", kKindNames[kind], sh.name, good ? "PASS" : "FAIL");
      ok &= good;
    }
    cases.push_back(std::move(c));
  }
  if (!ok) {
    std::printf("CHECKS FAILED: not timing wrong kernels\n");
    return 1;
  }

  // 2. Timing. GB/s is "-": the kernels re-read a and b from caches and shared memory, so the
  //    bytes moved have no simple formula. GFLOP/s is the number to compare.
  print_bench_header();
  std::vector<double> median(cases.size() * kKinds, 0.0);
  for (size_t ci = 0; ci < cases.size(); ++ci) {
    Case& c = cases[ci];
    const double flops = 2.0 * M * c.shape.K * c.shape.N;
    for (int kind = 0; kind < kKinds; ++kind) {
      if (kind == kCublas && !have_cublas) continue;
      auto r = bench_median([&] { run((Kind)kind, c); });
      char label[40];
      std::snprintf(label, sizeof label, "%s %s", kKindNames[kind], c.shape.name);
      print_bench(label, r, 0.0, flops);
      median[ci * kKinds + kind] = r.median_ms;
    }
  }

  std::printf("\nratios of median times (above 1: the second kernel is faster):\n");
  std::printf("  %-10s %12s %16s %17s\n", "shape", "tiled/reg", "reg-scalar/reg",
              have_cublas ? "reg % of cublas" : "");
  for (size_t ci = 0; ci < cases.size(); ++ci) {
    const double* t = &median[ci * kKinds];
    std::printf("  %-10s %11.2fx %15.2fx", cases[ci].shape.name, t[kTiled] / t[kReg],
                t[kRegScalar] / t[kReg]);
    // reg's throughput as a share of cuBLAS: cublas time / reg time.
    if (have_cublas) std::printf(" %16.1f%%", 100.0 * t[kCublas] / t[kReg]);
    std::printf("\n");
  }
#ifdef MINIGPT_WITH_CUBLAS
  CUBLAS_CHECK(cublasDestroy(handle));
#endif
  return 0;
}
