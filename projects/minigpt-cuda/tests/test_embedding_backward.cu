// Tests for the embedding backward pass (dwte by atomicAdd, dwpe by a sum over the batch)
// against the CPU reference. Sizes are chosen so that B * T * C and T * C are not multiples
// of the 256-thread block, and many cases repeat token ids so that atomicAdds collide.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>
#include "common.cuh"
#include "embedding_ref.hpp"
#include "kernels/embedding.cuh"
#include "testing.hpp"

static bool check(bool cond, const char* name) {
  std::printf("%-28s %s\n", name, cond ? "PASS" : "FAIL");
  return cond;
}

// Tolerance for random FP32 values. Each gradient element is a sum of n terms (its initial
// value plus every dout row that maps to it) with |x| <= max_abs. A recursive FP32 sum in any
// order is off from the exact sum by at most (n - 1) * u * sum|x| <= n^2 * u * max_abs,
// u = 2^-24. GPU and CPU may add in different orders, so they can differ by twice that.
static float sum_tol(int64_t n, float max_abs) {
  return 2.f * (float)n * (float)n * 0x1p-24f * max_abs;
}

// Rounds to a multiple of 1/64. A sum of such values stays exact in FP32 while its magnitude
// is below 2^24 / 64 = 262,144 (24 significand bits), whatever the order of the additions.
// Every test below that uses them keeps |sum| under 3,000, so it can demand bit-exact results
// even though atomicAdd order changes from run to run.
static std::vector<float> quantized(size_t n, uint32_t seed) {
  std::vector<float> v = random_vector(n, seed);
  for (auto& x : v) x = std::round(x * 64.f) / 64.f;
  return v;
}

// Deterministic token ids in [0, V) from the shared xorshift helper.
static std::vector<int32_t> random_tokens(size_t n, int V, uint32_t seed) {
  std::vector<float> u = random_vector(n, seed, 0.f, 1.f);
  std::vector<int32_t> ids(n);
  for (size_t i = 0; i < n; ++i) {
    int id = (int)(u[i] * V);
    ids[i] = id < V ? id : V - 1;  // u == 1.0 maps to V - 1
  }
  return ids;
}

// Largest number of (b, t) rows that share one valid id.
static int64_t max_repeats(const std::vector<int32_t>& tokens, int V) {
  std::vector<int64_t> count(V, 0);
  int64_t m = 0;
  for (int32_t tok : tokens)
    if (tok >= 0 && tok < V && ++count[tok] > m) m = count[tok];
  return m;
}

// Uploads the gradients and inputs, runs embedding_backward `calls` times, downloads both.
static void run_gpu(std::vector<float>& dwte, std::vector<float>& dwpe,
                    const std::vector<float>& dout, const std::vector<int32_t>& tokens, int B,
                    int T, int C, int V, int calls = 1) {
  DeviceBuffer<float> d_dwte(dwte.size()), d_dwpe(dwpe.size()), d_dout(dout.size());
  DeviceBuffer<int32_t> d_tok(tokens.size());
  d_dwte.upload(dwte.data());
  d_dwpe.upload(dwpe.data());
  d_dout.upload(dout.data());
  d_tok.upload(tokens.data());
  for (int i = 0; i < calls; ++i)
    embedding_backward(d_dwte.data(), d_dwpe.data(), d_dout.data(), d_tok.data(), B, T, C, V);
  d_dwte.download(dwte.data());
  d_dwpe.download(dwpe.data());
}

// Random dout and ids, zeroed gradients, compared with the reference within sum_tol.
static bool check_shape(int B, int T, int C, int V, uint32_t seed, const char* name) {
  auto tokens = random_tokens((size_t)B * T, V, seed);
  auto dout = random_vector((size_t)B * T * C, seed + 1);  // |x| <= 1
  std::vector<float> dwte((size_t)V * C, 0.f), dwpe((size_t)T * C, 0.f);
  std::vector<float> ref_wte = dwte, ref_wpe = dwpe;
  run_gpu(dwte, dwpe, dout, tokens, B, T, C, V);
  embedding_backward_ref(ref_wte, ref_wpe, dout, tokens, B, T, C, V);
  char label[64];
  std::snprintf(label, sizeof label, "%s/dwte", name);
  bool ok = all_close(dwte, ref_wte, sum_tol(max_repeats(tokens, V) + 1, 1.f), 0.f, label);
  std::snprintf(label, sizeof label, "%s/dwpe", name);
  ok &= all_close(dwpe, ref_wpe, sum_tol(B + 1, 1.f), 0.f, label);
  return ok;
}

// Exact case: quantized dout and initial gradients, so the result must match bit for bit.
static bool check_exact(const std::vector<int32_t>& tokens, int B, int T, int C, int V,
                        uint32_t seed, const char* name) {
  auto dout = quantized((size_t)B * T * C, seed);
  auto dwte = quantized((size_t)V * C, seed + 1);  // nonzero start: checks that it accumulates
  auto dwpe = quantized((size_t)T * C, seed + 2);
  std::vector<float> ref_wte = dwte, ref_wpe = dwpe;
  run_gpu(dwte, dwpe, dout, tokens, B, T, C, V);
  embedding_backward_ref(ref_wte, ref_wpe, dout, tokens, B, T, C, V);
  char label[64];
  std::snprintf(label, sizeof label, "%s/dwte", name);
  bool ok = all_close(dwte, ref_wte, 0.f, 0.f, label);
  std::snprintf(label, sizeof label, "%s/dwpe", name);
  ok &= all_close(dwpe, ref_wpe, 0.f, 0.f, label);
  return ok;
}

int main() {
  bool ok = true;

  // 1. Random shapes. B * T * C = 1221, 1, 255, 257 and 395,780; T * C = 407, 1, 255, 257 and
  //    197,890. None is a multiple of 256, so both kernels end with a partial block.
  ok &= check_shape(3, 37, 11, 65, 1, "shape/3x37x11");
  ok &= check_shape(1, 1, 1, 1, 2, "shape/1x1x1");
  ok &= check_shape(1, 5, 51, 7, 3, "shape/1x5x51");
  ok &= check_shape(1, 1, 257, 3, 4, "shape/1x1x257");
  ok &= check_shape(2, 257, 770, 1000, 5, "shape/2x257x770");

  // 2. Collisions, exact. Worst case first: all 268 rows hold the same id, so 268 threads add
  //    into each of the C addresses of that row. Then 303 rows over only 3 ids.
  {
    const int B = 4, T = 67, C = 13, V = 9;  // B*T*C = 3484
    std::vector<int32_t> tokens((size_t)B * T, 5);
    ok &= check_exact(tokens, B, T, C, V, 11, "collide/one id");
  }
  {
    const int B = 3, T = 101, C = 37, V = 3;  // B*T*C = 11,211
    ok &= check_exact(random_tokens((size_t)B * T, V, 12), B, T, C, V, 13, "collide/3 ids");
  }

  // 3. Known values: dout[b, t, c] = 1 everywhere. dwte[v, c] must equal the number of times v
  //    occurs and dwpe[t, c] must equal B; rows of unused ids stay exactly 0.
  {
    const int B = 3, T = 7, C = 5, V = 6;
    std::vector<int32_t> tokens = {0, 0, 0, 2, 2, 5, 0,   // id 0 four times in one row
                                   2, 2, 2, 2, 2, 2, 2,   // id 2 at every position
                                   5, 0, 2, 5, 5, 0, 2};  // ids 1, 3 and 4 never occur
    std::vector<float> dout((size_t)B * T * C, 1.f);
    std::vector<float> dwte((size_t)V * C, 0.f), dwpe((size_t)T * C, 0.f);
    run_gpu(dwte, dwpe, dout, tokens, B, T, C, V);
    std::vector<int> count(V, 0);
    for (int32_t tok : tokens) ++count[tok];
    bool good = true;
    for (int v = 0; v < V; ++v)
      for (int c = 0; c < C; ++c) good &= dwte[(size_t)v * C + c] == (float)count[v];
    for (float g : dwpe) good &= g == (float)B;
    ok &= check(good, "known/counts");
  }

  // 4. Accumulation: two calls add the gradient twice on top of the initial values.
  {
    const int B = 2, T = 19, C = 23, V = 4;
    auto tokens = random_tokens((size_t)B * T, V, 21);
    auto dout = quantized((size_t)B * T * C, 22);
    auto dwte = quantized((size_t)V * C, 23);
    auto dwpe = quantized((size_t)T * C, 24);
    std::vector<float> ref_wte = dwte, ref_wpe = dwpe;
    run_gpu(dwte, dwpe, dout, tokens, B, T, C, V, 2);
    embedding_backward_ref(ref_wte, ref_wpe, dout, tokens, B, T, C, V);
    embedding_backward_ref(ref_wte, ref_wpe, dout, tokens, B, T, C, V);
    ok &= all_close(dwte, ref_wte, 0.f, 0.f, "accumulate/dwte x2");
    ok &= all_close(dwpe, ref_wpe, 0.f, 0.f, "accumulate/dwpe x2");
  }

  // 5. dwpe with more rows than T: rows t >= T keep their values exactly.
  {
    const int B = 3, T = 5, C = 9, V = 4, maxT = 16;
    auto tokens = random_tokens((size_t)B * T, V, 31);
    auto dout = quantized((size_t)B * T * C, 32);
    std::vector<float> dwte((size_t)V * C, 0.f), dwpe((size_t)maxT * C, 7.f);
    std::vector<float> ref_wte = dwte, ref_wpe = dwpe;
    run_gpu(dwte, dwpe, dout, tokens, B, T, C, V);
    embedding_backward_ref(ref_wte, ref_wpe, dout, tokens, B, T, C, V);
    ok &= all_close(dwpe, ref_wpe, 0.f, 0.f, "dwpe/longer than T");
  }

  // 6. Out-of-range ids (-1 and V) add nothing to dwte and never write outside it: dwte sits
  //    inside a buffer with one guard row before and after, and the guard rows must stay 0.
  {
    const int B = 2, T = 3, C = 37, V = 10;
    std::vector<int32_t> tokens = {4, -1, 9, 10, 4, 4};
    auto dout = quantized((size_t)B * T * C, 41);
    DeviceBuffer<float> d_wte((size_t)(V + 2) * C), d_wpe((size_t)T * C), d_dout(dout.size());
    DeviceBuffer<int32_t> d_tok(tokens.size());
    d_wte.zero();
    d_wpe.zero();
    d_dout.upload(dout.data());
    d_tok.upload(tokens.data());
    embedding_backward(d_wte.data() + C, d_wpe.data(), d_dout.data(), d_tok.data(), B, T, C, V);
    std::vector<float> padded(d_wte.size()), dwpe(d_wpe.size());
    d_wte.download(padded.data());
    d_wpe.download(dwpe.data());
    std::vector<float> ref_wte((size_t)V * C, 0.f), ref_wpe((size_t)T * C, 0.f);
    embedding_backward_ref(ref_wte, ref_wpe, dout, tokens, B, T, C, V);
    bool good = true;
    for (int c = 0; c < C; ++c) good &= padded[c] == 0.f && padded[(size_t)(V + 1) * C + c] == 0.f;
    for (size_t i = 0; i < ref_wte.size(); ++i) good &= padded[C + i] == ref_wte[i];
    ok &= check(good, "ids/out of range skipped");
    ok &= all_close(dwpe, ref_wpe, 0.f, 0.f, "ids/dwpe all rows");
  }

  // 7. Forward and backward agree. The embedding is linear in (wte, wpe), so for any dout:
  //    <forward(wte, wpe), dout> = <wte, dwte> + <wpe, dwpe>, with dwte, dwpe from zero.
  //    All inputs are multiples of 1/64 in [-1, 1]: forward sums and gradients (|sum| <= 48)
  //    are exact, every product is a multiple of 2^-12, and every partial sum of both double
  //    dot products stays under 2^13, far inside double's 53 bits: both sides are exact and
  //    must be equal.
  {
    const int B = 4, T = 12, C = 49, V = 7;
    auto tokens = random_tokens((size_t)B * T, V, 51);
    auto wte = quantized((size_t)V * C, 52), wpe = quantized((size_t)T * C, 53);
    auto dout = quantized((size_t)B * T * C, 54);
    DeviceBuffer<int32_t> d_tok(tokens.size());
    DeviceBuffer<float> d_wte(wte.size()), d_wpe(wpe.size()), d_out(dout.size());
    d_tok.upload(tokens.data());
    d_wte.upload(wte.data());
    d_wpe.upload(wpe.data());
    embedding_forward(d_out.data(), d_tok.data(), d_wte.data(), d_wpe.data(), B, T, C, V);
    std::vector<float> out(dout.size());
    d_out.download(out.data());
    std::vector<float> dwte(wte.size(), 0.f), dwpe(wpe.size(), 0.f);
    run_gpu(dwte, dwpe, dout, tokens, B, T, C, V);
    double lhs = 0.0, rhs = 0.0;
    for (size_t i = 0; i < out.size(); ++i) lhs += (double)out[i] * dout[i];
    for (size_t i = 0; i < wte.size(); ++i) rhs += (double)wte[i] * dwte[i];
    for (size_t i = 0; i < wpe.size(); ++i) rhs += (double)wpe[i] * dwpe[i];
    std::printf("%-28s %s  lhs=%.6f rhs=%.6f\n", "adjoint/fwd vs bwd", lhs == rhs ? "PASS" : "FAIL",
                lhs, rhs);
    ok &= lhs == rhs;
  }

  std::printf("%s\n", ok ? "ALL PASS" : "SOME TESTS FAILED");
  return ok ? 0 : 1;
}
