// Tests for the token loader and batch sampler (src/data.hpp) on synthetic corpora:
// file format, (B, T) input/target layout, offset range and uniformity, determinism per seed,
// error cases, and the upload of a batch to the GPU.
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>
#include "common.cuh"
#include "data.hpp"

static bool check(bool cond, const char* name) {
  std::printf("%-28s %s\n", name, cond ? "PASS" : "FAIL");
  return cond;
}

// Synthetic corpus: token i is a fixed function of i, so expected batches are computed from
// the formula, independently of what the loader read from disk.
static uint16_t corpus_token(int64_t i, int vocab) {
  return static_cast<uint16_t>((i * 7 + i / 13) % vocab);
}

// Writes tokens as uint16 little-endian, byte by byte (the format of tools/prepare_data.py).
static void write_tokens(const std::string& path, const std::vector<uint16_t>& tokens) {
  std::FILE* f = std::fopen(path.c_str(), "wb");
  if (!f) throw std::runtime_error("cannot create " + path);
  for (uint16_t v : tokens) {
    unsigned char b[2] = {static_cast<unsigned char>(v & 0xFF), static_cast<unsigned char>(v >> 8)};
    std::fwrite(b, 1, 2, f);
  }
  std::fclose(f);
}

template <typename F>
static bool throws(F&& fn) {
  try { fn(); } catch (const std::exception&) { return true; }
  return false;
}

int main() {
  bool ok = true;
  const std::string path = "test_data_corpus.bin";  // written to the working directory

  // 1. File format: round trip through disk, including ids that need the high byte.
  std::vector<uint16_t> corpus(10007);  // odd length, not a round number
  for (int64_t i = 0; i < (int64_t)corpus.size(); ++i) corpus[i] = corpus_token(i, 65);
  corpus[1] = 255; corpus[2] = 256; corpus[3] = 65535;  // byte-order sentinels
  write_tokens(path, corpus);
  ok &= check(load_tokens(path) == corpus, "load/round trip");
  {
    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) throw std::runtime_error("cannot create " + path);
    std::fputs("abc", f);  // 3 bytes: not a whole number of uint16 tokens
    std::fclose(f);
  }
  ok &= check(throws([&] { load_tokens(path); }), "load/odd byte count throws");
  ok &= check(throws([] { load_tokens("no_such_file.bin"); }), "load/missing file throws");

  // 2. Layout: x[b, t] = token(o_b + t), y[b, t] = token(o_b + t + 1), checked against the
  // formula over 200 batches of (B, T) = (5, 33), sizes that match no block or warp size.
  for (int64_t i = 0; i < (int64_t)corpus.size(); ++i) corpus[i] = corpus_token(i, 65);
  write_tokens(path, corpus);
  {
    BatchSampler s(load_tokens(path), 5, 33, 1234);
    bool layout = true, shifted = true, range = true;
    for (int it = 0; it < 200; ++it) {
      Batch b = s.next();
      layout &= b.B == 5 && b.T == 33 && b.x.size() == 5u * 33 && b.y.size() == 5u * 33;
      for (int r = 0; r < b.B; ++r) {
        const int64_t o = b.offsets[r];
        range &= o >= 0 && o + b.T < (int64_t)corpus.size();
        if (!range) break;
        for (int t = 0; t < b.T; ++t) {
          layout &= b.x[r * b.T + t] == corpus_token(o + t, 65);
          layout &= b.y[r * b.T + t] == corpus_token(o + t + 1, 65);
          if (t + 1 < b.T) shifted &= b.y[r * b.T + t] == b.x[r * b.T + t + 1];
        }
      }
    }
    ok &= check(range, "batch/offsets in range");
    ok &= check(layout, "batch/x,y match corpus");
    ok &= check(shifted, "batch/y is x shifted by one");
  }

  // 3. Offsets: on a 50-token corpus with T = 8 there are 42 valid offsets (0..41). Draw 42,000
  // and check every offset appears, including both ends, and the counts look uniform.
  // Chi-square with 41 degrees of freedom has mean 41 and std ~9; 80 is beyond the 99.9th
  // percentile, and the seed is fixed, so the test is deterministic.
  {
    std::vector<uint16_t> small(50);
    for (int i = 0; i < 50; ++i) small[i] = corpus_token(i, 65);
    BatchSampler s(small, 42, 8, 99);
    std::vector<int64_t> count(s.num_offsets(), 0);
    bool range = s.num_offsets() == 42;
    for (int it = 0; it < 1000 && range; ++it)
      for (int64_t o : s.next().offsets) {
        if (o < 0 || o >= s.num_offsets()) { range = false; break; }
        ++count[o];
      }
    bool all_hit = range;
    double chi2 = 0.0;
    for (int64_t c : count) { all_hit &= c > 0; chi2 += (c - 1000.0) * (c - 1000.0) / 1000.0; }
    ok &= check(all_hit && count.front() > 0 && count.back() > 0, "offsets/all 42 reachable");
    std::printf("%-28s %s  chi2=%.1f (limit 80, df=41)\n", "offsets/uniform", range && chi2 < 80.0
                ? "PASS" : "FAIL", chi2);
    ok &= range && chi2 < 80.0;
  }

  // 4. Determinism: same seed -> same batches; another seed -> different offsets.
  {
    BatchSampler a(corpus, 8, 16, 7), b(corpus, 8, 16, 7), c(corpus, 8, 16, 8);
    bool same = true;
    int differ = 0;
    for (int it = 0; it < 10; ++it) {
      Batch ba = a.next(), bb = b.next(), bc = c.next();
      same &= ba.offsets == bb.offsets && ba.x == bb.x && ba.y == bb.y;
      for (int r = 0; r < 8; ++r) differ += ba.offsets[r] != bc.offsets[r];
    }
    ok &= check(same, "seed/same seed same batches");
    ok &= check(differ > 70, "seed/different seeds differ");  // 80 draws over 9,991 offsets
  }

  // 5. Edge cases: exactly T + 1 tokens gives one valid window; fewer, or B/T <= 0, throws.
  {
    std::vector<uint16_t> tiny = {3, 1, 4, 1, 5};
    BatchSampler s(tiny, 3, 4, 1);
    Batch b = s.next();
    bool one = s.num_offsets() == 1 && b.offsets == std::vector<int64_t>{0, 0, 0} &&
               b.x[4] == 3 && b.y[4] == 1 && b.y[11] == 5;
    ok &= check(one, "edge/exactly T+1 tokens");
    ok &= check(throws([&] { BatchSampler(tiny, 1, 5, 1); }), "edge/too few tokens throws");
    ok &= check(throws([&] { BatchSampler(tiny, 0, 2, 1); }), "edge/B=0 throws");
    ok &= check(throws([&] { BatchSampler(tiny, 1, 0, 1); }), "edge/T=0 throws");
  }

  // 6. GPU: a batch uploaded to a DeviceBatch comes back bit for bit.
  {
    BatchSampler s(corpus, 5, 33, 2024);
    Batch b = s.next();
    DeviceBatch d(5, 33);
    d.upload(b);
    std::vector<int32_t> x(d.x.size()), y(d.y.size());
    d.x.download(x.data());
    d.y.download(y.data());
    ok &= check(x == b.x && y == b.y, "device/upload round trip");
    DeviceBatch wrong(4, 33);
    ok &= check(throws([&] { wrong.upload(b); }), "device/shape mismatch throws");
  }

  std::remove(path.c_str());
  std::printf("%s\n", ok ? "ALL PASS" : "SOME TESTS FAILED");
  return ok ? 0 : 1;
}
