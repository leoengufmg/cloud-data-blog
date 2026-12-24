// Token and position embeddings, forward pass. Implemented in embedding.cu.
// All arrays are contiguous, row-major, on the device:
//   tokens (B, T) int32 ids in [0, V)    wte (V, C) token embedding table
//   wpe (>= T, C) position embeddings    out (B, T, C)
#pragma once
#include <cstdint>

// out[b, t, :] = wte[tokens[b, t], :] + wpe[t, :]
// One thread per output element. An id outside [0, V) is never used as an index: its whole
// output row is set to NaN, so a bad batch shows up in the loss instead of reading
// out of bounds. out must not overlap the inputs.
void embedding_forward(float* out, const int32_t* tokens, const float* wte, const float* wpe,
                       int B, int T, int C, int V);
