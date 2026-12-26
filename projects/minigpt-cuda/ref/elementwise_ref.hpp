// CPU references for the element-wise kernels: one plain loop each, one float at a time.
#pragma once
#include <vector>

// out[i] = a[i] + b[i]
inline std::vector<float> add_ref(const std::vector<float>& a, const std::vector<float>& b) {
  std::vector<float> out(a.size());
  for (size_t i = 0; i < a.size(); ++i) out[i] = a[i] + b[i];
  return out;
}

// out[i] = s * x[i]
inline std::vector<float> scale_ref(const std::vector<float>& x, float s) {
  std::vector<float> out(x.size());
  for (size_t i = 0; i < x.size(); ++i) out[i] = s * x[i];
  return out;
}

// x[i] += y[i], in place
inline void residual_add_ref(std::vector<float>& x, const std::vector<float>& y) {
  for (size_t i = 0; i < x.size(); ++i) x[i] += y[i];
}
