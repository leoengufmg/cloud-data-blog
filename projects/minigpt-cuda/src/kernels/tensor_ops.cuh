// Fill and copy helpers for Tensor views (any strides). Implemented in tensor_ops.cu.
#pragma once
#include "tensor.cuh"

// Sets every element of the view to `value`.
void tensor_fill(Tensor t, float value);

// dst[i] = src[i] for every logical index i. Shapes must match; strides may differ.
// dst and src must not overlap in memory.
void tensor_copy(Tensor dst, Tensor src);

// Copies numel() floats from contiguous host memory (row-major) into the view.
void tensor_upload(Tensor dst, const float* host);

// Copies the view into numel() floats of contiguous host memory (row-major).
void tensor_download(Tensor src, float* host);
