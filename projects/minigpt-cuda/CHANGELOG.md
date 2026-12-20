# Changelog

- Day 00 — Project skeleton: CMake, DeviceBuffer, GpuTimer, test helpers, smoke test, compile check without a GPU.
- Day 01 — Tensor views: `src/tensor.cuh` (shape up to 4D, strides, numel, transpose/slice views over DeviceBuffer), strided fill/copy and host transfers in `src/kernels/tensor_ops.cu`, `tests/test_tensor.cu`.
