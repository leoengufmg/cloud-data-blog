// CPU reference for random initialization: a sequential SplitMix64 generator (pre-mixed seed).
// The GPU computes output i directly from (seed, i); this reference steps the state
// one value at a time, so a match checks the counter-based jump-ahead as well.
#pragma once
#include <cmath>
#include <cstdint>
#include <vector>

struct SplitMix64 {
  uint64_t state;
  // The stream for `seed` starts from the mixed seed, as on the GPU.
  explicit SplitMix64(uint64_t seed) : state(seed) { state = finalize(state); }
  static uint64_t finalize(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
  }
  uint64_t next() {
    state += 0x9E3779B97F4A7C15ull;
    return finalize(state);
  }
  // Top 24 bits as an exact float k / 2^24 in [0, 1).
  float next_unit() { return std::ldexp((float)(next() >> 40), -24); }
};

inline std::vector<float> uniform_ref(size_t n, uint64_t seed, float lo, float hi) {
  SplitMix64 rng(seed);
  std::vector<float> out(n);
  for (size_t i = 0; i < n; ++i) out[i] = lo + (hi - lo) * rng.next_unit();
  return out;
}

// Box-Muller on consecutive pairs: element 2p gets the cosine, 2p+1 the sine.
inline std::vector<float> normal_ref(size_t n, uint64_t seed, float mean, float std) {
  const float two_pi = 6.2831853f;
  SplitMix64 rng(seed);
  std::vector<float> out(n);
  for (size_t i = 0; i < n; i += 2) {
    float u1 = std::ldexp((float)((rng.next() >> 40) + 1), -24);  // (k + 1) / 2^24, in (0, 1]
    float u2 = rng.next_unit();                                    // k / 2^24, in [0, 1)
    float r = std::sqrt(-2.0f * std::log(u1));
    out[i] = mean + std * (r * std::cos(two_pi * u2));
    if (i + 1 < n) out[i + 1] = mean + std * (r * std::sin(two_pi * u2));
  }
  return out;
}
