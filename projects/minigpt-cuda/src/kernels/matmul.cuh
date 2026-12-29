// Matrix multiply, forward pass. Implemented in matmul.cu.
// All arrays are contiguous, row-major FP32 on the device:
//   a (M, K)    b (K, N)    bias (N) or nullptr    out (M, N)
// In a GPT layer, M is the number of tokens (B * T), K the input features and N the output
// features, so out[m, :] is one token's activations times the weight matrix b.
#pragma once

// Which kernel computes the product. Both give out = a · b (+ bias) with FP32 accumulation.
enum class MatmulKernel {
  Naive,  // one thread per output, every operand read from global memory (Day 8)
  Tiled,  // one thread per output, 32 x 32 tiles of a and b staged in shared memory (Day 9)
  RegTiled,  // 4 x 4 outputs per thread held in registers, 64 x 64 per block (Day 10)
};

// out[m, n] = sum over k of a[m, k] * b[k, n], plus bias[n] when bias is not null.
// Sizes may be any value >= 0, multiples of the block or tile or not:
//   M == 0 or N == 0  nothing to compute, returns without a launch (pointers may be null)
//   K == 0            out is bias broadcast to every row, or zeros without bias
// a and b may be null only when K == 0. out must not overlap a, b or bias.
// The grid's y dimension limits M to 8 * 65,535 = 524,280 rows for Naive,
// 32 * 65,535 = 2,097,120 rows for Tiled and 64 * 65,535 = 4,194,240 rows for RegTiled.
void matmul_forward(float* out, const float* a, const float* b, const float* bias, int M, int K,
                    int N, MatmulKernel kernel = MatmulKernel::Naive);

// True when MatmulKernel::RegTiled loads its tiles with float4 (16-byte) reads for these
// operands: K and N multiples of 4 and a and b 16-byte aligned. Otherwise it falls back to
// scalar loads; both paths give the same result. Exposed so tests can cover both paths.
bool matmul_regtiled_vector_loads(const float* a, const float* b, int K, int N);
