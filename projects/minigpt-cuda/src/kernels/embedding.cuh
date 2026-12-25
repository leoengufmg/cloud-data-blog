// Token and position embeddings, forward and backward passes. Implemented in embedding.cu.
// All arrays are contiguous, row-major, on the device:
//   tokens (B, T) int32 ids in [0, V)    wte (V, C) token embedding table
//   wpe (>= T, C) position embeddings    out (B, T, C)
//   dout (B, T, C) gradient of the loss w.r.t. out; dwte (V, C) and dwpe (>= T, C) gradients
#pragma once
#include <cstdint>

// out[b, t, :] = wte[tokens[b, t], :] + wpe[t, :]
// One thread per output element. An id outside [0, V) is never used as an index: its whole
// output row is set to NaN, so a bad batch shows up in the loss instead of reading
// out of bounds. out must not overlap the inputs.
void embedding_forward(float* out, const int32_t* tokens, const float* wte, const float* wpe,
                       int B, int T, int C, int V);

// Backward of embedding_forward. ACCUMULATES into the gradients (zero them before the first
// micro-batch of a step):
//   dwte[v, :] += sum of dout[b, t, :] over every (b, t) with tokens[b, t] == v
//   dwpe[t, :] += sum of dout[b, t, :] over b, for t < T (rows t >= T are not touched)
// dwte uses atomicAdd because repeated ids collide: the summation order, and so the last
// bits of dwte, can change from run to run. dwpe has one owner thread per element and is
// the same on every run. Ids outside [0, V) add nothing to dwte; dwpe does not read ids.
// dwte and dwpe must not overlap each other or the inputs.
void embedding_backward(float* dwte, float* dwpe, const float* dout, const int32_t* tokens,
                        int B, int T, int C, int V);

// The two halves of embedding_backward, same contract, for timing them separately.
void embedding_backward_dwte(float* dwte, const float* dout, const int32_t* tokens, int B, int T,
                             int C, int V);
void embedding_backward_dwpe(float* dwpe, const float* dout, int B, int T, int C);
