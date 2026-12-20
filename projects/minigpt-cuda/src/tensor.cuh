// Tensor: a non-owning view (pointer + shape + strides) over float device memory.
// Memory is owned by DeviceBuffer (common.cuh); a Tensor only describes how to read it.
// Layout is row-major: the last dimension has stride 1 in a contiguous tensor.
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include "common.cuh"

constexpr int kMaxDims = 4;

// Host-side precondition check for shape and view errors (programming bugs, not CUDA errors).
#define TENSOR_CHECK(cond, msg)                                                  \
  do {                                                                           \
    if (!(cond)) {                                                               \
      std::fprintf(stderr, "Tensor error: %s (%s) at %s:%d\n", msg, #cond,       \
                   __FILE__, __LINE__);                                          \
      std::exit(EXIT_FAILURE);                                                   \
    }                                                                            \
  } while (0)

struct Tensor {
  float* data = nullptr;                 // address of element (0, 0, 0, 0)
  int ndim = 0;                          // 1 to 4
  int64_t shape[kMaxDims] = {1, 1, 1, 1};
  int64_t strides[kMaxDims] = {0, 0, 0, 0};  // in elements, not bytes

  __host__ __device__ int64_t numel() const {
    int64_t n = 1;
    for (int d = 0; d < ndim; ++d) n *= shape[d];
    return n;
  }

  // Memory offset of the i-th element in row-major logical order (0 <= i < numel()).
  // Peels off coordinates from the last dimension to the first.
  __host__ __device__ int64_t offset_of(int64_t i) const {
    int64_t off = 0;
    for (int d = ndim - 1; d >= 0; --d) {
      off += (i % shape[d]) * strides[d];
      i /= shape[d];
    }
    return off;
  }

  // True when the strides are exactly the row-major strides of the shape.
  bool is_contiguous() const {
    int64_t expected = 1;
    for (int d = ndim - 1; d >= 0; --d) {
      if (shape[d] != 1 && strides[d] != expected) return false;
      expected *= shape[d];
    }
    return true;
  }
};

// Contiguous row-major view of `data` with the given shape (1 to 4 dims, each >= 1).
inline Tensor make_tensor(float* data, std::initializer_list<int64_t> shape) {
  TENSOR_CHECK(shape.size() >= 1 && shape.size() <= kMaxDims, "ndim must be 1 to 4");
  Tensor t;
  t.data = data;
  t.ndim = (int)shape.size();
  int d = 0;
  for (int64_t s : shape) {
    TENSOR_CHECK(s >= 1, "every dimension must be >= 1");
    t.shape[d++] = s;
  }
  int64_t stride = 1;
  for (int k = t.ndim - 1; k >= 0; --k) {
    t.strides[k] = stride;
    stride *= t.shape[k];
  }
  return t;
}

// Contiguous view over a DeviceBuffer; the shape must fit in the buffer.
inline Tensor make_tensor(DeviceBuffer<float>& buf,
                          std::initializer_list<int64_t> shape) {
  Tensor t = make_tensor(buf.data(), shape);
  TENSOR_CHECK((size_t)t.numel() <= buf.size(),
               "shape does not fit in the buffer");
  return t;
}

// Swaps two dimensions without moving data: the result is usually non-contiguous.
inline Tensor transpose(Tensor t, int d0, int d1) {
  TENSOR_CHECK(d0 >= 0 && d0 < t.ndim && d1 >= 0 && d1 < t.ndim,
               "bad transpose dims");
  int64_t s = t.shape[d0];  t.shape[d0] = t.shape[d1];  t.shape[d1] = s;
  int64_t st = t.strides[d0]; t.strides[d0] = t.strides[d1]; t.strides[d1] = st;
  return t;
}

// Keeps indices [start, start + len) of dimension `dim`; shares memory with `t`.
inline Tensor slice(Tensor t, int dim, int64_t start, int64_t len) {
  TENSOR_CHECK(dim >= 0 && dim < t.ndim, "bad slice dim");
  TENSOR_CHECK(start >= 0 && len >= 1 && start + len <= t.shape[dim], "slice out of range");
  t.data += start * t.strides[dim];
  t.shape[dim] = len;
  return t;
}
