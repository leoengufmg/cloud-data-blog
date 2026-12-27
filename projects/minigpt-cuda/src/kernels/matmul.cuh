// Matrix multiply, forward pass, naive version. Implemented in matmul.cu.
// All arrays are contiguous, row-major FP32 on the device:
//   a (M, K)    b (K, N)    bias (N) or nullptr    out (M, N)
// In a GPT layer, M is the number of tokens (B * T), K the input features and N the output
// features, so out[m, :] is one token's activations times the weight matrix b.
#pragma once

// out[m, n] = sum over k of a[m, k] * b[k, n], plus bias[n] when bias is not null.
// Naive kernel: one thread per output element, each reading a full row of a and column of b
// from global memory and accumulating in FP32. Sizes may be any value >= 0:
//   M == 0 or N == 0  nothing to compute, returns without a launch (pointers may be null)
//   K == 0            out is bias broadcast to every row, or zeros without bias
// a and b may be null only when K == 0. out must not overlap a, b or bias.
// M is limited to 8 * 65,535 = 524,280 rows by the grid's y dimension.
void matmul_forward(float* out, const float* a, const float* b, const float* bias, int M, int K,
                    int N);
