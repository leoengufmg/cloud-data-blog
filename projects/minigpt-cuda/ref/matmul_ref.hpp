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

// Backward pass reference (Day 11), straight from the definitions, with no transposed copies:
//   da[m, k] = sum over n of dout[m, n] * b[k, n]
//   db[k, n] = sum over m of a[m, k] * dout[m, n]
//   dbias[n] = sum over m of dout[m, n]
// Each sum is accumulated in double and rounded to float once. The *_abs fields hold the same
// sums of |terms|, which scale the test tolerances exactly like matmul_abs_sum_ref.
struct MatmulGradsRef {
  std::vector<float> da, db, dbias;
  std::vector<double> da_abs, db_abs, dbias_abs;
};

inline MatmulGradsRef matmul_backward_ref(const std::vector<float>& dout,
                                          const std::vector<float>& a,
                                          const std::vector<float>& b, int M, int K, int N) {
  MatmulGradsRef g;
  g.da.assign((size_t)M * K, 0.f);
  g.da_abs.assign((size_t)M * K, 0.0);
  g.db.assign((size_t)K * N, 0.f);
  g.db_abs.assign((size_t)K * N, 0.0);
  g.dbias.assign(N, 0.f);
  g.dbias_abs.assign(N, 0.0);
  for (int m = 0; m < M; ++m)
    for (int k = 0; k < K; ++k) {
      double acc = 0.0, abs_acc = 0.0;
      for (int n = 0; n < N; ++n) {
        const double t = (double)dout[(size_t)m * N + n] * b[(size_t)k * N + n];
        acc += t;
        abs_acc += std::fabs(t);
      }
      g.da[(size_t)m * K + k] = (float)acc;
      g.da_abs[(size_t)m * K + k] = abs_acc;
    }
  for (int k = 0; k < K; ++k)
    for (int n = 0; n < N; ++n) {
      double acc = 0.0, abs_acc = 0.0;
      for (int m = 0; m < M; ++m) {
        const double t = (double)a[(size_t)m * K + k] * dout[(size_t)m * N + n];
        acc += t;
        abs_acc += std::fabs(t);
      }
      g.db[(size_t)k * N + n] = (float)acc;
      g.db_abs[(size_t)k * N + n] = abs_acc;
    }
  for (int n = 0; n < N; ++n) {
    double acc = 0.0, abs_acc = 0.0;
    for (int m = 0; m < M; ++m) {
      acc += dout[(size_t)m * N + n];
      abs_acc += std::fabs((double)dout[(size_t)m * N + n]);
    }
    g.dbias[n] = (float)acc;
    g.dbias_abs[n] = abs_acc;
  }
  return g;
}
