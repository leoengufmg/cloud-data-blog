// Smoke test: proves the build, DeviceBuffer and the test harness work end to end.
#include "common.cuh"
#include "testing.hpp"

__global__ void scale_kernel(const float* x, float* y, float a, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = a * x[i];
}

int main() {
  const int n = 1000;  // deliberately not a multiple of the block size
  auto x = random_vector(n, 42);
  std::vector<float> want(n), got(n);
  for (int i = 0; i < n; ++i) want[i] = 2.5f * x[i];

  DeviceBuffer<float> dx(n), dy(n);
  dx.upload(x.data());
  scale_kernel<<<ceil_div(n, 256), 256>>>(dx.data(), dy.data(), 2.5f, n);
  CUDA_CHECK_LAUNCH();
  dy.download(got.data());
  return all_close(got, want, 1e-6f, 1e-6f, "smoke/scale") ? 0 : 1;
}
