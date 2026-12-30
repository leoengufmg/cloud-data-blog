// Matrix multiply, forward and backward passes. Implemented in matmul.cu.
// All arrays are contiguous, row-major FP32 on the device:
//   a (M, K)    b (K, N)    bias (N) or nullptr    out (M, N)
// In a GPT layer, M is the number of tokens (B * T), K the input features and N the output
// features, so out[m, :] is one token's activations times the weight matrix b.
#pragma once
#include <cstddef>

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

// ---- Backward pass (Day 11) ----
// The forward pass is out = a · b + bias with a (M, K), b (K, N), bias (N), out (M, N).
// Given dout = dL/dout (M, N), the gradients of a scalar loss L are
//   da    (M, K) = dout · bᵀ             da[m, k]  = sum over n of dout[m, n] * b[k, n]
//   db    (K, N) = aᵀ · dout             db[k, n]  = sum over m of a[m, k] * dout[m, n]
//   dbias (N)    = column sum of dout    dbias[n]  = sum over m of dout[m, n]
// da and db are computed by matmul_forward on transposed copies of b and a (see
// matmul_transpose), so they get whichever forward kernel `kernel` selects.
// Each of da, db and dbias may be null to skip that gradient. All three are overwritten, not
// accumulated into. Sizes may be any value >= 0:
//   N == 0  da is zeros (an empty sum); db and dbias have no elements
//   M == 0  db and dbias are zeros; da has no elements
//   K == 0  dbias is still the column sum; da and db have no elements
// scratch must hold matmul_backward_scratch_floats(M, K, N) floats (null if that is 0); it
// holds bᵀ while da is computed, then aᵀ while db is computed. No output may overlap an input,
// another output or scratch. Grid limits: M is limited by the forward kernel (da) and, if db
// is wanted, by matmul_transpose (2,097,120 rows); K is limited by the forward kernel (db) and,
// if da is wanted, by matmul_transpose.
void matmul_backward(float* da, float* db, float* dbias, const float* dout, const float* a,
                     const float* b, int M, int K, int N, float* scratch,
                     MatmulKernel kernel = MatmulKernel::RegTiled);

// Floats of scratch matmul_backward needs: max(K * N, M * K), the larger of bᵀ and aᵀ.
size_t matmul_backward_scratch_floats(int M, int K, int N);

// out (cols, rows) = in (rows, cols)ᵀ, both contiguous row-major FP32; a plain copy, so exact.
// 32 x 32 tiles go through shared memory so that both the reads and the writes are coalesced.
// rows == 0 or cols == 0: no launch. rows is limited to 32 * 65,535 = 2,097,120.
// out must not overlap in.
void matmul_transpose(float* out, const float* in, int rows, int cols);

// dbias[n] = sum over m of dout[m, n]: the bias gradient on its own (matmul_backward calls it).
// M == 0 writes zeros; N == 0 does nothing.
void matmul_bias_backward(float* dbias, const float* dout, int M, int N);
