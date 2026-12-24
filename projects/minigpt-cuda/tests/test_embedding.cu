// Tests for the token + position embedding forward pass against the CPU reference.
// Sizes are chosen so that B * T * C is not a multiple of the 256-thread block.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>
#include "common.cuh"
#include "data.hpp"
#include "embedding_ref.hpp"
#include "kernels/embedding.cuh"
#include "testing.hpp"

// Tolerance 0: each output is one FP32 addition of the same two inputs on both sides.
// IEEE 754 rounds a single add identically on CPU and GPU, and there is no multiply
// that could be fused into an FMA, so the results must be bit-identical.
constexpr float kTol = 0.f;

static bool check(bool cond, const char* name) {
  std::printf("%-28s %s\n", name, cond ? "PASS" : "FAIL");
  return cond;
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

// Uploads everything, runs the kernel, downloads out.
static std::vector<float> run_gpu(const std::vector<int32_t>& tokens, const std::vector<float>& wte,
                                  const std::vector<float>& wpe, int B, int T, int C, int V) {
  DeviceBuffer<int32_t> d_tok(tokens.size());
  DeviceBuffer<float> d_wte(wte.size()), d_wpe(wpe.size()), d_out((size_t)B * T * C);
  d_tok.upload(tokens.data());
  d_wte.upload(wte.data());
  d_wpe.upload(wpe.data());
  embedding_forward(d_out.data(), d_tok.data(), d_wte.data(), d_wpe.data(), B, T, C, V);
  std::vector<float> out(d_out.size());
  d_out.download(out.data());
  return out;
}

// Random tables and ids for one shape, compared with the reference.
static bool check_shape(int B, int T, int C, int V, uint32_t seed, const char* name) {
  auto tokens = random_tokens((size_t)B * T, V, seed);
  auto wte = random_vector((size_t)V * C, seed + 1);
  auto wpe = random_vector((size_t)T * C, seed + 2);
  return all_close(run_gpu(tokens, wte, wpe, B, T, C, V),
                   embedding_forward_ref(tokens, wte, wpe, B, T, C, V), kTol, kTol, name);
}

int main() {
  bool ok = true;

  // 1. Shapes: B * T * C = 1221, 1, 255, 257 and 197,890 (T = 257, C = 770, near GPT-2's 768);
  //    none of them is a multiple of 256, so every launch ends with a partial block.
  ok &= check_shape(3, 37, 11, 65, 1, "shape/3x37x11");
  ok &= check_shape(1, 1, 1, 1, 2, "shape/1x1x1");
  ok &= check_shape(1, 5, 51, 7, 3, "shape/1x5x51");
  ok &= check_shape(1, 1, 257, 3, 4, "shape/1x1x257");
  ok &= check_shape(1, 257, 770, 1000, 5, "shape/1x257x770");

  // 2. Every row picks the right table rows: wte[v, c] = 1000 v + c and wpe[t, c] = -c - 0.5,
  //    so out[b, t, c] must be exactly 1000 * tok - 0.5 (all values exact in FP32).
  {
    const int B = 2, T = 9, C = 13, V = 50;
    std::vector<int32_t> tokens = {0, 49, 7, 7, 7, 0, 49, 25, 1,   // first and last ids, repeats
                                   3, 3, 3, 3, 3, 3, 3, 3, 3};     // one id at every position
    std::vector<float> wte((size_t)V * C), wpe((size_t)T * C);
    for (int v = 0; v < V; ++v)
      for (int c = 0; c < C; ++c) wte[(size_t)v * C + c] = 1000.f * v + c;
    for (int t = 0; t < T; ++t)
      for (int c = 0; c < C; ++c) wpe[(size_t)t * C + c] = -c - 0.5f;
    auto got = run_gpu(tokens, wte, wpe, B, T, C, V);
    std::vector<float> want(got.size());
    for (size_t i = 0; i < want.size(); ++i) want[i] = 1000.f * tokens[i / C] - 0.5f;
    ok &= all_close(got, want, 0.f, 0.f, "rows/known values");
  }

  // 3. Positions matter: the same id at every position gives rows that differ by wpe only.
  {
    const int B = 1, T = 33, C = 7, V = 5;
    std::vector<int32_t> tokens(T, 2);
    auto wte = random_vector((size_t)V * C, 11);
    std::vector<float> wpe((size_t)T * C);
    for (int t = 0; t < T; ++t)
      for (int c = 0; c < C; ++c) wpe[(size_t)t * C + c] = (float)t;
    auto got = run_gpu(tokens, wte, wpe, B, T, C, V);
    bool same = true;
    for (int t = 0; t < T; ++t)
      for (int c = 0; c < C; ++c)
        same &= got[(size_t)t * C + c] == wte[2 * C + c] + (float)t;
    ok &= check(same, "rows/position added");
  }

  // 4. wpe may have more rows than T (block size > sequence length): only the first T are used.
  {
    const int B = 2, T = 5, C = 9, V = 4, maxT = 16;
    auto tokens = random_tokens((size_t)B * T, V, 21);
    auto wte = random_vector((size_t)V * C, 22);
    auto wpe = random_vector((size_t)maxT * C, 23);
    ok &= all_close(run_gpu(tokens, wte, wpe, B, T, C, V),
                    embedding_forward_ref(tokens, wte, wpe, B, T, C, V), kTol, kTol,
                    "wpe/longer than T");
  }

  // 5. Out-of-range ids (-1 and V) give NaN rows and leave the other rows correct.
  {
    const int B = 2, T = 3, C = 37, V = 10;
    std::vector<int32_t> tokens = {4, -1, 9, 10, 0, 4};
    auto wte = random_vector((size_t)V * C, 31);
    auto wpe = random_vector((size_t)T * C, 32);
    auto got = run_gpu(tokens, wte, wpe, B, T, C, V);
    auto want = embedding_forward_ref(tokens, wte, wpe, B, T, C, V);
    bool good = true;
    for (size_t i = 0; i < got.size(); ++i) {
      bool bad_row = tokens[i / C] < 0 || tokens[i / C] >= V;
      good &= bad_row ? std::isnan(got[i]) : got[i] == want[i];
    }
    ok &= check(good, "ids/out of range -> NaN");
  }

  // 6. End to end with Day 4's loader: a sampled batch on the GPU as DeviceBatch.x.
  {
    const int B = 5, T = 33, C = 19, V = 61;
    std::vector<uint16_t> corpus(10007);
    for (size_t i = 0; i < corpus.size(); ++i) corpus[i] = (uint16_t)((i * 7 + i / 13) % V);
    BatchSampler sampler(corpus, B, T, 1234);
    Batch batch = sampler.next();
    DeviceBatch db(B, T);
    db.upload(batch);
    auto wte = random_vector((size_t)V * C, 41);
    auto wpe = random_vector((size_t)T * C, 42);
    DeviceBuffer<float> d_wte(wte.size()), d_wpe(wpe.size()), d_out((size_t)B * T * C);
    d_wte.upload(wte.data());
    d_wpe.upload(wpe.data());
    embedding_forward(d_out.data(), db.x.data(), d_wte.data(), d_wpe.data(), B, T, C, V);
    std::vector<float> got(d_out.size());
    d_out.download(got.data());
    ok &= all_close(got, embedding_forward_ref(batch.x, wte, wpe, B, T, C, V), kTol, kTol,
                    "batch/from BatchSampler");
  }

  std::printf("%s\n", ok ? "ALL PASS" : "SOME TESTS FAILED");
  return ok ? 0 : 1;
}
