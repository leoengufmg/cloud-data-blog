// Host-side helpers for tests: deterministic random data and tolerant comparison.
#pragma once
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

// Deterministic, platform-independent RNG (xorshift32) so CPU and GPU tests see the same inputs.
inline std::vector<float> random_vector(size_t n, uint32_t seed, float lo = -1.f, float hi = 1.f) {
  std::vector<float> v(n);
  uint32_t s = seed ? seed : 1u;
  for (auto& x : v) {
    s ^= s << 13; s ^= s >> 17; s ^= s << 5;
    x = lo + (hi - lo) * (s / 4294967295.0f);
  }
  return v;
}

// Returns true when |got - want| <= atol + rtol * |want| for every element (NaN always fails).
// Prints the global max error and, on failure, the first failing index.
inline bool all_close(const std::vector<float>& got, const std::vector<float>& want,
                      float atol, float rtol, const char* name) {
  if (got.size() != want.size()) {
    std::printf("%-28s FAIL  size mismatch: got %zu, want %zu\n", name, got.size(), want.size());
    return false;
  }
  double max_err = 0.0; size_t first_bad = got.size();
  for (size_t i = 0; i < got.size(); ++i) {
    double err = std::fabs((double)got[i] - want[i]);
    if (err > max_err) max_err = err;
    if (!(err <= atol + rtol * std::fabs(want[i])) && first_bad == got.size()) first_bad = i;
  }
  bool ok = first_bad == got.size();
  if (ok) std::printf("%-28s PASS  max_err=%.3e\n", name, max_err);
  else std::printf("%-28s FAIL  max_err=%.3e  first bad at %zu: got %g want %g\n", name, max_err,
                   first_bad, (double)got[first_bad], (double)want[first_bad]);
  return ok;
}
