// CPU reference for LayerNorm forward, in double precision, straight from the definition:
// one sequential loop per row for the mean, one for the variance around it, one for the output.
//   mean = (1 / C) * sum x,  var = (1 / C) * sum (x - mean)^2,  rstd = 1 / sqrt(var + eps)
//   out  = (x - mean) * rstd * weight + bias
// eps is the FP32 value the GPU adds, widened to double.
#pragma once
#include <cmath>
#include <cstdint>
#include <vector>

struct LayerNormRef {
  std::vector<double> out;   // (N, C)
  std::vector<double> mean;  // (N)
  std::vector<double> rstd;  // (N)
};

inline LayerNormRef layernorm_forward_ref(const std::vector<float>& x,
                                          const std::vector<float>& weight,
                                          const std::vector<float>& bias, int64_t N, int C,
                                          float eps) {
  LayerNormRef r;
  r.out.resize((size_t)N * C);
  r.mean.resize(N);
  r.rstd.resize(N);
  for (int64_t n = 0; n < N; ++n) {
    const float* xr = x.data() + n * C;
    double sum = 0.0;
    for (int c = 0; c < C; ++c) sum += xr[c];
    const double m = sum / C;
    double var = 0.0;
    for (int c = 0; c < C; ++c) var += (xr[c] - m) * (xr[c] - m);
    var /= C;
    const double s = 1.0 / std::sqrt(var + (double)eps);
    for (int c = 0; c < C; ++c) r.out[n * C + c] = (xr[c] - m) * s * weight[c] + bias[c];
    r.mean[n] = m;
    r.rstd[n] = s;
  }
  return r;
}
