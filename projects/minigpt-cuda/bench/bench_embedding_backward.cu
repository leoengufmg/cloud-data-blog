// Embedding backward benchmark at GPT-2 small sizes: what atomic contention costs.
//   atomic      the library dwte path (embedding_backward_dwte): one atomicAdd per dout element
//   sorted      a deterministic alternative that exists only here: the ids are grouped by
//               value on the host (counting sort, not timed), then one thread per (v, c)
//               owns dwte[v, c] and adds its rows in a fixed order. No atomics.
// Each runs on three id distributions: uniform over V, 64 distinct ids, and a single id.
// dwpe (embedding_backward_dwpe) reads no ids, so it is timed once, at the end.
// Every kernel is checked against the CPU reference before it is timed.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>
#include "bench.hpp"
#include "common.cuh"
#include "embedding_ref.hpp"
#include "kernels/embedding.cuh"
#include "testing.hpp"

constexpr int kBlock = 256;

// Thread idx = v * C + c owns dwte[v, c]. rows[start[v] .. start[v + 1]) lists the (b, t)
// rows holding id v, in increasing order, so the sum order is the same on every run.
__global__ void dwte_sorted_kernel(float* dwte, const float* dout, const int32_t* start,
                                   const int32_t* rows, int C, int64_t VC) {
  int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= VC) return;
  int v = (int)(idx / C);
  int c = (int)(idx % C);
  int begin = start[v], end = start[v + 1];
  if (begin == end) return;  // id v is not in the batch
  float sum = 0.f;
  for (int k = begin; k < end; ++k) sum += dout[(int64_t)rows[k] * C + c];
  dwte[idx] += sum;
}

// Counting sort of row indices by id: start has V + 1 offsets, rows has B * T entries.
static void group_by_id(const std::vector<int32_t>& tokens, int V, std::vector<int32_t>& start,
                        std::vector<int32_t>& rows) {
  start.assign(V + 1, 0);
  for (int32_t tok : tokens) ++start[tok + 1];
  for (int v = 0; v < V; ++v) start[v + 1] += start[v];
  std::vector<int32_t> next(start.begin(), start.end() - 1);
  rows.resize(tokens.size());
  for (size_t i = 0; i < tokens.size(); ++i) rows[next[tokens[i]]++] = (int32_t)i;
}

int main() {
  const int B = 8, T = 1024, C = 768, V = 50257;  // GPT-2 small: 6.3M dout elements
  const int BT = B * T;
  const int64_t n = (int64_t)BT * C, VC = (int64_t)V * C;
  const unsigned grid_vc = (unsigned)((VC + kBlock - 1) / kBlock);

  int dev = 0;
  cudaDeviceProp prop;
  CUDA_CHECK(cudaGetDevice(&dev));
  CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
  std::printf("device: %s (sm_%d%d), theoretical peak bandwidth ~%.0f GB/s\n", prop.name,
              prop.major, prop.minor, peak_bandwidth_gbs(dev));

  // Multiples of 1/64 in [-1, 1]: every dwte sum (at most 8,192 terms, |sum| <= 8,192) stays
  // below 2^24 / 64 and is exact in FP32 in any order, so the checks demand a bit-exact match.
  auto dout = random_vector((size_t)n, 1);
  for (auto& x : dout) x = std::round(x * 64.f) / 64.f;
  DeviceBuffer<float> d_dout(n), d_dwte(VC), d_dwpe((size_t)T * C);
  d_dout.upload(dout.data());

  struct Case { const char* name; int distinct; };
  const Case cases[] = {{"uniform", V}, {"64 ids", 64}, {"one id", 1}};
  auto u = random_vector(BT, 2, 0.f, 1.f);
  bool header = false;

  for (const Case& cs : cases) {
    // Ids spread over the whole table: distinct values 0, step, 2 * step, ... below V.
    const int step = V / cs.distinct;
    std::vector<int32_t> tokens(BT);
    for (int i = 0; i < BT; ++i) {
      int k = (int)(u[i] * cs.distinct);
      tokens[i] = (k < cs.distinct ? k : cs.distinct - 1) * step;
    }
    std::vector<int32_t> start, rows;
    group_by_id(tokens, V, start, rows);
    DeviceBuffer<int32_t> d_tok(BT), d_start(start.size()), d_rows(rows.size());
    d_tok.upload(tokens.data());
    d_start.upload(start.data());
    d_rows.upload(rows.data());

    // 1. Correctness first, from zeroed gradients.
    std::vector<float> want_wte(VC, 0.f), want_wpe((size_t)T * C, 0.f), got(VC);
    embedding_backward_ref(want_wte, want_wpe, dout, tokens, B, T, C, V);
    char label[48];
    bool ok = true;
    d_dwte.zero();
    embedding_backward_dwte(d_dwte.data(), d_dout.data(), d_tok.data(), B, T, C, V);
    d_dwte.download(got.data());
    std::snprintf(label, sizeof label, "check/atomic %s", cs.name);
    ok &= all_close(got, want_wte, 0.f, 0.f, label);
    d_dwte.zero();
    dwte_sorted_kernel<<<grid_vc, kBlock>>>(d_dwte.data(), d_dout.data(), d_start.data(),
                                            d_rows.data(), C, VC);
    CUDA_CHECK_LAUNCH();
    d_dwte.download(got.data());
    std::snprintf(label, sizeof label, "check/sorted %s", cs.name);
    ok &= all_close(got, want_wte, 0.f, 0.f, label);
    if (!ok) {
      std::printf("CHECKS FAILED: not timing wrong kernels\n");
      return 1;
    }

    // 2. Timing. The gradients keep accumulating across runs, which does not change the work.
    //    GB/s counts only the unavoidable traffic, reading dout and the ids once, so the
    //    rows compare how fast each kernel consumes the gradient.
    const double bytes = 4.0 * n + 4.0 * BT;
    if (!header) { print_bench_header(); header = true; }
    std::snprintf(label, sizeof label, "atomic %s", cs.name);
    auto r = bench_median([&] {
      embedding_backward_dwte(d_dwte.data(), d_dout.data(), d_tok.data(), B, T, C, V);
    });
    print_bench(label, r, bytes, 0);
    std::snprintf(label, sizeof label, "sorted %s", cs.name);
    r = bench_median([&] {
      dwte_sorted_kernel<<<grid_vc, kBlock>>>(d_dwte.data(), d_dout.data(), d_start.data(),
                                              d_rows.data(), C, VC);
      CUDA_CHECK_LAUNCH();
    });
    print_bench(label, r, bytes, 0);
  }

  // dwpe: one owner thread per (t, c) sums B values. Check it, then time it. Every sum has 8
  // terms, so with quantized dout it is exact and must match bit for bit.
  {
    std::vector<int32_t> no_ids(BT, 0);  // the reference needs ids; dwpe ignores them
    std::vector<float> want_wte(VC, 0.f), want_wpe((size_t)T * C, 0.f), got((size_t)T * C);
    embedding_backward_ref(want_wte, want_wpe, dout, no_ids, B, T, C, V);
    d_dwpe.zero();
    embedding_backward_dwpe(d_dwpe.data(), d_dout.data(), B, T, C);
    d_dwpe.download(got.data());
    if (!all_close(got, want_wpe, 0.f, 0.f, "check/dwpe")) {
      std::printf("CHECKS FAILED: not timing wrong kernels\n");
      return 1;
    }
    // Reads dout once and does a read-modify-write of dwpe.
    const double bytes = 4.0 * n + 8.0 * T * C;
    auto r = bench_median([&] {
      embedding_backward_dwpe(d_dwpe.data(), d_dout.data(), B, T, C);
    });
    print_bench("dwpe", r, bytes, 0);
  }
  return 0;
}
