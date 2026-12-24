// CPU reference for the embedding forward pass: three plain nested loops, no index tricks.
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
