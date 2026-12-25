// CPU references for the embedding forward and backward passes: plain nested loops, no index
// tricks, no atomics.
#pragma once
#include <cstdint>
#include <limits>
#include <vector>

// out[b, t, c] = wte[tokens[b, t], c] + wpe[t, c]; rows with an id outside [0, V) are NaN.
inline std::vector<float> embedding_forward_ref(const std::vector<int32_t>& tokens,
                                                const std::vector<float>& wte,
                                                const std::vector<float>& wpe,
                                                int B, int T, int C, int V) {
  std::vector<float> out((size_t)B * T * C);
  for (int b = 0; b < B; ++b) {
    for (int t = 0; t < T; ++t) {
      int32_t tok = tokens[(size_t)b * T + t];
      float* row = &out[((size_t)b * T + t) * C];
      for (int c = 0; c < C; ++c) {
        if (tok < 0 || tok >= V) row[c] = std::numeric_limits<float>::quiet_NaN();
        else row[c] = wte[(size_t)tok * C + c] + wpe[(size_t)t * C + c];
      }
    }
  }
  return out;
}

// Backward, accumulating like the kernel: walks the batch in order and adds each dout row to
// the dwte row of its id (skipped when the id is outside [0, V)) and to the dwpe row of its
// position. One sequential FP32 sum per element, in (b, t) order.
inline void embedding_backward_ref(std::vector<float>& dwte, std::vector<float>& dwpe,
                                   const std::vector<float>& dout,
                                   const std::vector<int32_t>& tokens, int B, int T, int C,
                                   int V) {
  for (int b = 0; b < B; ++b) {
    for (int t = 0; t < T; ++t) {
      int32_t tok = tokens[(size_t)b * T + t];
      const float* g = &dout[((size_t)b * T + t) * C];
      for (int c = 0; c < C; ++c) {
        if (tok >= 0 && tok < V) dwte[(size_t)tok * C + c] += g[c];
        dwpe[(size_t)t * C + c] += g[c];
      }
    }
  }
}
