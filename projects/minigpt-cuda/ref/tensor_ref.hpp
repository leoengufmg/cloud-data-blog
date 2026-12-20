// CPU reference for strided tensor access: plain nested loops over four dimensions.
// Deliberately different from the GPU code (which unravels a linear index) so the two
// implementations check each other.
#pragma once
#include <cstdint>
#include <vector>

struct HostView {
  int64_t offset = 0;                 // element offset of index (0,0,0,0) in the base array
  int64_t shape[4] = {1, 1, 1, 1};    // unused trailing dims are padded at the front with 1
  int64_t strides[4] = {0, 0, 0, 0};
};

// Gathers a strided view of `base` into a contiguous row-major vector.
inline std::vector<float> gather_ref(const std::vector<float>& base, const HostView& v) {
  std::vector<float> out;
  for (int64_t a = 0; a < v.shape[0]; ++a)
    for (int64_t b = 0; b < v.shape[1]; ++b)
      for (int64_t c = 0; c < v.shape[2]; ++c)
        for (int64_t d = 0; d < v.shape[3]; ++d)
          out.push_back(base[v.offset + a * v.strides[0] + b * v.strides[1] +
                             c * v.strides[2] + d * v.strides[3]]);
  return out;
}

// Writes contiguous `values` into the strided view of `base` (inverse of gather_ref).
inline void scatter_ref(std::vector<float>& base, const HostView& v, const std::vector<float>& values) {
  size_t k = 0;
  for (int64_t a = 0; a < v.shape[0]; ++a)
    for (int64_t b = 0; b < v.shape[1]; ++b)
      for (int64_t c = 0; c < v.shape[2]; ++c)
        for (int64_t d = 0; d < v.shape[3]; ++d)
          base[v.offset + a * v.strides[0] + b * v.strides[1] + c * v.strides[2] +
               d * v.strides[3]] = values[k++];
}
