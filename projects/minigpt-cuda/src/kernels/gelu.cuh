// GELU activation, forward and backward, with the tanh approximation GPT-2 uses:
//   gelu(x) = 0.5 * x * (1 + tanh(u)),   u = sqrt(2 / pi) * (x + 0.044715 * x^3)
// Implemented in gelu.cu. All arrays are contiguous FP32 on the device.
// The kernels evaluate the same function through the exact identity
//   0.5 * (1 + tanh(u)) = 1 / (1 + exp(-2u)),
// which keeps full relative precision for large negative x, where 1 + tanh(u) cancels (down to
// x of about -9.9; below that the result is subnormal or 0, under 1e-30 in magnitude).
// Every finite input gives a finite output: large positive x gives x (gradient 1), large
// negative x gives 0 or a value below 1e-30 in magnitude (gradient likewise). For infinite
// inputs, gelu(+inf) = +inf and gelu(-inf) = 0, with gradients 1 and 0; NaN gives NaN.
// With a bias, the FP32 sum x + bias can overflow to +-inf even for finite x and bias; it is
// then treated as that infinite input.
#pragma once
#include <cstdint>

// out[i] = gelu(x[i]) for i < n. out may be x (in place). n == 0 does nothing.
void gelu_forward(float* out, const float* x, int64_t n);

// dx[i] = gelu'(x[i]) * dout[i] for i < n, where x is the forward pass input. dx is
// overwritten, not accumulated into. dx may be dout or x (in place). n == 0 does nothing.
void gelu_backward(float* dx, const float* x, const float* dout, int64_t n);

// Bias fused into the activation, for x of shape (rows, cols) and bias of shape (cols):
//   out[r, c] = gelu(x[r, c] + bias[c])
// One pass over memory instead of a bias-add pass followed by a GELU pass.
// out may be x. rows == 0 or cols == 0 does nothing.
void gelu_bias_forward(float* out, const float* x, const float* bias, int64_t rows,
                       int64_t cols);

// Backward of gelu_bias_forward: dx[r, c] = gelu'(x[r, c] + bias[c]) * dout[r, c].
// dx is also the gradient of the pre-activation x + bias, so the bias gradient is its column
// sum: call matmul_bias_backward(dbias, dx, rows, cols) from matmul.cuh.
// dx may be dout or x. rows == 0 or cols == 0 does nothing.
void gelu_bias_backward(float* dx, const float* x, const float* bias, const float* dout,
                        int64_t rows, int64_t cols);
