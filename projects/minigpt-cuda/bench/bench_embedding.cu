// Embedding forward benchmark at GPT-2 small sizes: why the thread-to-element mapping matters.
//   embedding   the library kernel: consecutive threads take consecutive channels c (coalesced)
//   strided     same math, but consecutive threads take consecutive rows (b, t) for one c,
//               so each warp touches 32 different rows (uncoalesced). Exists only here.
// Both are checked against the CPU reference before timing.
#include <cstdint>
#include <vector>
#include "bench.hpp"
#include "common.cuh"
#include "embedding_ref.hpp"
#include "kernels/embedding.cuh"
#include "testing.hpp"

constexpr int kBlock = 256;

// Thread idx owns out[bt * C + c] with c = idx / (B * T) and bt = idx % (B * T).
__global__ void embedding_strided_kernel(float* out, const int32_t* tokens, const float* wte,
                                         const float* wpe, int BT, int T, int C, int V,
                                         int64_t n) {
  int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n) return;
  int c = (int)(idx / BT);
  int64_t bt = idx % BT;
  int t = (int)(bt % T);
  int tok = tokens[bt];
  float v = (tok < 0 || tok >= V) ? NAN : wte[(int64_t)tok * C + c] + wpe[(int64_t)t * C + c];
  out[bt * C + c] = v;
}

int main() {
  const int B = 8, T = 1024, C = 768, V = 50257;  // GPT-2 small: 6.3M outputs, 25 MiB of out
  const int64_t n = (int64_t)B * T * C;
  const unsigned grid = (unsigned)((n + kBlock - 1) / kBlock);

  int dev = 0;
  cudaDeviceProp prop;
  CUDA_CHECK(cudaGetDevice(&dev));
  CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
  std::printf("device: %s (sm_%d%d), theoretical peak bandwidth ~%.0f GB/s\n", prop.name,
              prop.major, prop.minor, peak_bandwidth_gbs(dev));

  std::vector<int32_t> tokens((size_t)B * T);
  auto u = random_vector(tokens.size(), 1, 0.f, 1.f);
  for (size_t i = 0; i < tokens.size(); ++i) tokens[i] = (int32_t)(u[i] * (V - 1));
  auto wte = random_vector((size_t)V * C, 2);
  auto wpe = random_vector((size_t)T * C, 3);
  DeviceBuffer<int32_t> d_tok(tokens.size());
  DeviceBuffer<float> d_wte(wte.size()), d_wpe(wpe.size()), d_out(n);
  d_tok.upload(tokens.data());
  d_wte.upload(wte.data());
  d_wpe.upload(wpe.data());

  // 1. Correctness first. One FP32 add per output on both sides: exact match required.
  auto want = embedding_forward_ref(tokens, wte, wpe, B, T, C, V);
  std::vector<float> got(n);
  bool ok = true;
  embedding_forward(d_out.data(), d_tok.data(), d_wte.data(), d_wpe.data(), B, T, C, V);
  d_out.download(got.data());
  ok &= all_close(got, want, 0.f, 0.f, "check/embedding");
  d_out.zero();
  embedding_strided_kernel<<<grid, kBlock>>>(d_out.data(), d_tok.data(), d_wte.data(),
                                             d_wpe.data(), B * T, T, C, V, n);
  CUDA_CHECK_LAUNCH();
  d_out.download(got.data());
  ok &= all_close(got, want, 0.f, 0.f, "check/strided");
  if (!ok) {
    std::printf("CHECKS FAILED: not timing wrong kernels\n");
    return 1;
  }

  // 2. Timing. Minimum traffic: read the ids, gather one wte row per output row, read wpe
  //    once, write out. A wpe row reused across the batch may come from cache, which is why
  //    it is counted once. No FLOP column: one add per 8+ bytes is pure memory traffic.
  const double bytes = 4.0 * B * T + 4.0 * n + 4.0 * T * C + 4.0 * n;
  print_bench_header();
  auto r = bench_median([&] {
    embedding_forward(d_out.data(), d_tok.data(), d_wte.data(), d_wpe.data(), B, T, C, V);
  });
  print_bench("embedding", r, bytes, 0);
  r = bench_median([&] {
    embedding_strided_kernel<<<grid, kBlock>>>(d_out.data(), d_tok.data(), d_wte.data(),
                                               d_wpe.data(), B * T, T, C, V, n);
    CUDA_CHECK_LAUNCH();
  });
  print_bench("strided", r, bytes, 0);
  return 0;
}
