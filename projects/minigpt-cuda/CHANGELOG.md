# Changelog

- Day 00 — Project skeleton: CMake, DeviceBuffer, GpuTimer, test helpers, smoke test, compile check without a GPU.
- Day 01 — Tensor views: `src/tensor.cuh` (shape up to 4D, strides, numel, transpose/slice views over DeviceBuffer), strided fill/copy and host transfers in `src/kernels/tensor_ops.cu`, `tests/test_tensor.cu`.
- Day 02 — Random initialization: stateless counter-based RNG (SplitMix64) kernels for uniform and normal (Box-Muller) init of Tensor views in `src/kernels/init.cu`, sequential CPU reference in `ref/init_ref.hpp`, `tests/test_init.cu`.
- Day 03 — Test and benchmark harness: `ref/bench.hpp` (warm-up + median-of-N timing with CUDA events, GB/s and GFLOP/s helpers, theoretical peak bandwidth), `bench/bench_smoke.cu` (copy, saxpy and an FMA chain, checked against CPU references before timing), README section on running tests and benchmarks.
