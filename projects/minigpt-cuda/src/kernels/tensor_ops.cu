// Strided fill/copy kernels and host transfers for Tensor views.
#include "tensor_ops.cuh"

namespace {

constexpr int kBlock = 256;

// One thread per logical element; works for any strides.
__global__ void fill_kernel(Tensor t, float value, int64_t n) {
  int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) t.data[t.offset_of(i)] = value;
}

__global__ void copy_kernel(Tensor dst, Tensor src, int64_t n) {
  int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst.data[dst.offset_of(i)] = src.data[src.offset_of(i)];
}

unsigned int num_blocks(int64_t n) {
  int64_t blocks = (n + kBlock - 1) / kBlock;
  TENSOR_CHECK(blocks <= 0x7fffffff, "tensor too large for a 1D grid");
  return (unsigned int)blocks;
}

bool same_shape(const Tensor& a, const Tensor& b) {
  if (a.ndim != b.ndim) return false;
  for (int d = 0; d < a.ndim; ++d)
    if (a.shape[d] != b.shape[d]) return false;
  return true;
}

// Same shape as t, contiguous row-major strides, pointing at `data`.
Tensor contiguous_like(const Tensor& t, float* data) {
  Tensor c = t;
  c.data = data;
  int64_t stride = 1;
  for (int d = c.ndim - 1; d >= 0; --d) {
    c.strides[d] = stride;
    stride *= c.shape[d];
  }
  return c;
}

}  // namespace

void tensor_fill(Tensor t, float value) {
  TENSOR_CHECK(t.ndim >= 1 && t.data != nullptr, "tensor_fill on an empty Tensor");
  int64_t n = t.numel();
  fill_kernel<<<num_blocks(n), kBlock>>>(t, value, n);
  CUDA_CHECK_LAUNCH();
}

void tensor_copy(Tensor dst, Tensor src) {
  TENSOR_CHECK(dst.ndim >= 1 && dst.data != nullptr && src.data != nullptr,
               "tensor_copy on an empty Tensor");
  TENSOR_CHECK(same_shape(dst, src), "tensor_copy shape mismatch");
  int64_t n = dst.numel();
  copy_kernel<<<num_blocks(n), kBlock>>>(dst, src, n);
  CUDA_CHECK_LAUNCH();
}

void tensor_upload(Tensor dst, const float* host) {
  int64_t n = dst.numel();
  if (dst.is_contiguous()) {
    CUDA_CHECK(cudaMemcpy(dst.data, host, n * sizeof(float),
                          cudaMemcpyHostToDevice));
    return;
  }
  // Non-contiguous: stage contiguously, then scatter with the strided copy kernel.
  DeviceBuffer<float> staging(n);
  staging.upload(host);
  tensor_copy(dst, contiguous_like(dst, staging.data()));
  CUDA_CHECK(cudaDeviceSynchronize());  // wait before freeing staging
}

void tensor_download(Tensor src, float* host) {
  int64_t n = src.numel();
  if (src.is_contiguous()) {
    CUDA_CHECK(cudaMemcpy(host, src.data, n * sizeof(float), cudaMemcpyDeviceToHost));
    return;
  }
  // Non-contiguous: gather into a contiguous buffer first, then one bulk copy to the host.
  DeviceBuffer<float> staging(n);
  tensor_copy(contiguous_like(src, staging.data()), src);
  staging.download(host);  // cudaMemcpy waits for the copy kernel on the default stream
}
