// CPU reference for the matrix multiply: the textbook triple loop, accumulated in double.
// All matrices are row-major std::vector<float>: a (M, K), b (K, N), bias (N) or empty.
#pragma once
#include <cmath>
#include <vector>

// out[m, n] = sum over k of a[m, k] * b[k, n] (+ bias[n]), summed in double and rounded to
// float once at the end, so it is far more accurate than any FP32 kernel it checks.
inline std::vector<float> matmul_forward_ref(const std::vector<float>& a,
                                             const std::vector<float>& b,
                                             const std::vector<float>& bias, int M, int K,
                                             int N) {
  std::vector<float> out((size_t)M * N);
  for (int m = 0; m < M; ++m)
    for (int n = 0; n < N; ++n) {
      double acc = bias.empty() ? 0.0 : (double)bias[n];
      for (int k = 0; k < K; ++k) acc += (double)a[(size_t)m * K + k] * b[(size_t)k * N + n];
      out[(size_t)m * N + n] = (float)acc;
    }
  return out;
}

// s[m, n] = sum over k of |a[m, k] * b[k, n]| (+ |bias[n]|). Any order of FP32 multiply-adds
// over these K (+ 1) terms is within gamma * s[m, n] of the exact result (Higham, "Accuracy
// and Stability of Numerical Algorithms", ch. 3), so s scales the test tolerance.
inline std::vector<double> matmul_abs_sum_ref(const std::vector<float>& a,
                                              const std::vector<float>& b,
                                              const std::vector<float>& bias, int M, int K,
                                              int N) {
  std::vector<double> s((size_t)M * N);
  for (int m = 0; m < M; ++m)
    for (int n = 0; n < N; ++n) {
      double acc = bias.empty() ? 0.0 : std::fabs((double)bias[n]);
      for (int k = 0; k < K; ++k)
        acc += std::fabs((double)a[(size_t)m * K + k] * b[(size_t)k * N + n]);
      s[(size_t)m * N + n] = acc;
    }
  return s;
}
