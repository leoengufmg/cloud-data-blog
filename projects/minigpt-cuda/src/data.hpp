// Token data for training: loads a uint16 token file written by tools/prepare_data.py and
// samples random (B, T) batches of inputs x and next-token targets y.
// The host part is plain C++17; DeviceBatch (CUDA builds only) holds a batch on the GPU.
#pragma once
#include <cstdint>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// Reads a raw little-endian uint16 token file (no header). Throws on I/O or format errors.
inline std::vector<uint16_t> load_tokens(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open token file: " + path);
  std::vector<unsigned char> bytes((std::istreambuf_iterator<char>(f)),
                                   std::istreambuf_iterator<char>());
  if (f.bad()) throw std::runtime_error("error reading token file: " + path);
  if (bytes.size() % 2 != 0)
    throw std::runtime_error("token file size is not a multiple of 2 bytes: " + path);
  std::vector<uint16_t> tokens(bytes.size() / 2);
  for (size_t i = 0; i < tokens.size(); ++i)  // byte order fixed by the format, not the machine
    tokens[i] = static_cast<uint16_t>(bytes[2 * i] | (bytes[2 * i + 1] << 8));
  return tokens;
}

// One batch in row-major (B, T) layout: x[b*T + t] is an input token and y[b*T + t] the token
// that follows it in the corpus. offsets[b] is where row b starts in the token stream.
struct Batch {
  int B = 0, T = 0;
  std::vector<int32_t> x, y;
  std::vector<int64_t> offsets;
};

// Samples batches of B windows of T + 1 consecutive tokens at uniformly random offsets.
// Deterministic: the same tokens, seed and call sequence give the same batches.
class BatchSampler {
 public:
  BatchSampler(std::vector<uint16_t> tokens, int B, int T, uint64_t seed)
      : tokens_(std::move(tokens)), B_(B), T_(T), state_(seed) {
    if (B <= 0 || T <= 0) throw std::invalid_argument("B and T must be positive");
    if (tokens_.size() < static_cast<size_t>(T) + 1)
      throw std::invalid_argument("need at least T + 1 tokens to sample a window");
  }

  // Valid offsets are 0 .. num_offsets() - 1: the window [o, o + T] must fit in the corpus.
  int64_t num_offsets() const { return static_cast<int64_t>(tokens_.size()) - T_; }
  const std::vector<uint16_t>& tokens() const { return tokens_; }
  int B() const { return B_; }
  int T() const { return T_; }

  Batch next() {
    Batch batch;
    batch.B = B_;
    batch.T = T_;
    batch.x.resize(static_cast<size_t>(B_) * T_);
    batch.y.resize(static_cast<size_t>(B_) * T_);
    batch.offsets.resize(B_);
    for (int b = 0; b < B_; ++b) {
      const int64_t o = uniform_index(num_offsets());
      batch.offsets[b] = o;
      for (int t = 0; t < T_; ++t) {
        batch.x[static_cast<size_t>(b) * T_ + t] = tokens_[o + t];
        batch.y[static_cast<size_t>(b) * T_ + t] = tokens_[o + t + 1];  // shifted by one
      }
    }
    return batch;
  }

 private:
  // SplitMix64: a small, well-mixed 64-bit generator with a single word of state.
  uint64_t next_u64() {
    uint64_t z = (state_ += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
  }
  // Uniform integer in [0, n) without modulo bias: reject the top partial range of 2^64.
  int64_t uniform_index(int64_t n) {
    const uint64_t un = static_cast<uint64_t>(n);
    const uint64_t limit = UINT64_MAX - UINT64_MAX % un;  // a multiple of n
    uint64_t r;
    do { r = next_u64(); } while (r >= limit);
    return static_cast<int64_t>(r % un);
  }

  std::vector<uint16_t> tokens_;
  int B_, T_;
  uint64_t state_;
};

#ifdef __CUDACC__
#include "common.cuh"

// A batch on the GPU, ready for the embedding kernel: int32 ids in (B, T) row-major order.
struct DeviceBatch {
  DeviceBuffer<int32_t> x, y;
  DeviceBatch(int B, int T)
      : x(static_cast<size_t>(B) * T), y(static_cast<size_t>(B) * T) {}
  void upload(const Batch& batch) {
    if (batch.x.size() != x.size() || batch.y.size() != y.size())
      throw std::invalid_argument("batch shape does not match DeviceBatch");
    x.upload(batch.x.data());
    y.upload(batch.y.data());
  }
};
#endif
