// Element-wise kernels: add, scale and residual add. Implemented in elementwise.cu.
// All arrays are contiguous FP32 on the device, n elements each. n == 0 does nothing.
// Every op has two code paths, chosen with ElementwisePath:
//   Scalar  one float per load and store; works at any float alignment
//   Vec4    float4 (16-byte) loads and stores for the first 4 * (n / 4) elements, then a
//           scalar tail for the last n % 4; every pointer must be 16-byte aligned
//   Auto    Vec4 when every pointer is 16-byte aligned, Scalar otherwise (the default)
// Each output is one FP32 add or multiply in both paths, so they give bit-identical results.
// out may be the same pointer as an input (in place), but must not partially overlap one.
#pragma once
#include <cstdint>

enum class ElementwisePath { Auto, Scalar, Vec4 };

// out[i] = a[i] + b[i]
void elementwise_add(float* out, const float* a, const float* b, int64_t n,
                     ElementwisePath path = ElementwisePath::Auto);

// out[i] = s * x[i]
void elementwise_scale(float* out, const float* x, float s, int64_t n,
                       ElementwisePath path = ElementwisePath::Auto);

// x[i] += y[i]: the residual connection x = x + f(x), updated in place. The same call also
// accumulates a gradient, since the residual passes its gradient through unchanged.
void residual_add(float* x, const float* y, int64_t n,
                  ElementwisePath path = ElementwisePath::Auto);

// True when p is a multiple of 16 bytes, the alignment a float4 load or store needs.
bool is_vec4_aligned(const void* p);
