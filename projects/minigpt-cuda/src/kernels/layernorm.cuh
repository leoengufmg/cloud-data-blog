// LayerNorm forward over the last dimension, as in GPT-2 (biased variance, eps inside the sqrt):
//   mean[r] = (1 / C) * sum_c x[r, c]
//   var[r]  = (1 / C) * sum_c (x[r, c] - mean[r])^2
//   rstd[r] = 1 / sqrt(var[r] + eps)
//   out[r, c] = (x[r, c] - mean[r]) * rstd[r] * weight[c] + bias[c]
// Implemented in layernorm.cu. All arrays are contiguous FP32 on the device: x and out are
// (N, C) row-major, weight and bias are (C), mean and rstd are (N).
// The variance is computed in a second pass around the mean, not as E[x^2] - E[x]^2, so rows
// with a large offset keep their precision. Squares of |x - mean| above about 1.8e19 overflow
// FP32; activations in a trained GPT stay far below that.
#pragma once
#include <cstdint>

// Normalizes each of the N rows of x. mean and rstd receive the per-row statistics that the
// backward pass needs; either may be null to skip saving it (inference). out may be x (in
// place). N == 0 does nothing (pointers may then be null). Requires C >= 1 and eps >= 0; with
// eps == 0, a constant row has variance 0 and gives rstd = inf and NaN outputs.
void layernorm_forward(float* out, float* mean, float* rstd, const float* x,
                       const float* weight, const float* bias, int64_t N, int C,
                       float eps = 1e-5f);
