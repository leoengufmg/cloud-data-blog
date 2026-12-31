// CPU reference for GELU (tanh approximation), in double precision, one element at a time.
//   gelu(x)  = 0.5 * x * (1 + tanh(u)),   u = sqrt(2 / pi) * (x + 0.044715 * x^3)
//   gelu'(x) = 0.5 * (1 + tanh(u)) + 0.5 * x * (1 - tanh(u)^2) * u'(x)
// With p = 0.5 * (1 + tanh(u)) and q = 0.5 * (1 - tanh(u)) = 1 - p this reads
//   gelu(x) = x * p,   gelu'(x) = p + 2 * x * u' * p * q.
// p and q are computed as 1 / (1 + exp(-2u)) and 1 / (1 + exp(2u)), each straight from the
// definition of tanh, so neither comes from subtracting two numbers close to 1. The plain
// tanh form is kept too (gelu_tanh_form, gelu_grad_tanh_form): tests check that both agree
// where the tanh form is accurate.
#pragma once
#include <cmath>
#include <vector>

constexpr double kGeluSqrt2OverPi = 0.79788456080286535588;  // sqrt(2 / pi)
constexpr double kGeluCubic = 0.044715;

inline double gelu_ref_u(double x) { return kGeluSqrt2OverPi * (x + kGeluCubic * x * x * x); }

inline double gelu_ref(double x) {
  const double p = 1.0 / (1.0 + std::exp(-2.0 * gelu_ref_u(x)));
  return x * p;
}

// Returns gelu'(x); if mag is not null, also |p| + |2 * x * u' * p * q|, the size of the two
// terms, which scales the error bound of a float computation of the sum.
inline double gelu_grad_ref(double x, double* mag = nullptr) {
  const double u = gelu_ref_u(x);
  const double du = kGeluSqrt2OverPi * (1.0 + 3.0 * kGeluCubic * x * x);
  const double p = 1.0 / (1.0 + std::exp(-2.0 * u));
  const double q = 1.0 / (1.0 + std::exp(2.0 * u));
  const double t = 2.0 * x * du * p * q;
  if (mag) *mag = std::fabs(p) + std::fabs(t);
  return p + t;
}

// The formulas exactly as written above, with std::tanh.
inline double gelu_tanh_form(double x) {
  return 0.5 * x * (1.0 + std::tanh(gelu_ref_u(x)));
}
inline double gelu_grad_tanh_form(double x) {
  const double t = std::tanh(gelu_ref_u(x));
  const double du = kGeluSqrt2OverPi * (1.0 + 3.0 * kGeluCubic * x * x);
  return 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * du;
}

// Vector versions matching the GPU API. With a bias (not empty; its size is cols), the input of
// element i is the FP32 sum x[i] + bias[i % cols], rounded once exactly as the GPU rounds it.
inline std::vector<double> gelu_forward_ref(const std::vector<float>& x,
                                            const std::vector<float>& bias = {}) {
  std::vector<double> out(x.size());
  for (size_t i = 0; i < x.size(); ++i) {
    const float v = bias.empty() ? x[i] : x[i] + bias[i % bias.size()];
    out[i] = gelu_ref(v);
  }
  return out;
}

// dx[i] = gelu'(v) * dout[i]; mag[i] = (|p| + |t|) * |dout[i]| for the error bound.
inline std::vector<double> gelu_backward_ref(const std::vector<float>& x,
                                             const std::vector<float>& dout,
                                             std::vector<double>* mag,
                                             const std::vector<float>& bias = {}) {
  std::vector<double> dx(x.size());
  if (mag) mag->assign(x.size(), 0.0);
  for (size_t i = 0; i < x.size(); ++i) {
    const float v = bias.empty() ? x[i] : x[i] + bias[i % bias.size()];
    double m = 0.0;
    dx[i] = gelu_grad_ref(v, &m) * dout[i];
    if (mag) (*mag)[i] = m * std::fabs((double)dout[i]);
  }
  return dx;
}
