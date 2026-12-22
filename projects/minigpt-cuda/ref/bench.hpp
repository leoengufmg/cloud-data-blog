// Benchmark helpers: warm-up + median-of-N timing with CUDA events, and throughput math.
// Used by bench/bench_*.cu. Always check a kernel against its CPU reference before timing it.
#pragma once
#include <algorithm>
#include <cstdio>
#include <vector>
#include "common.cuh"

struct BenchResult {
  float median_ms = 0.f;  // the number to report: robust to one-off slow runs
  float min_ms = 0.f;     // best case, close to what the hardware can do
  float max_ms = 0.f;     // a large max vs median means noisy runs (clocks, other work)
  int samples = 0;
};

// Calls fn() `warmup` times untimed, then `samples` times, timing each call on its own with
// CUDA events, and returns the median, min and max in milliseconds.
// fn must enqueue its GPU work on the default stream (a plain <<<grid, block>>> launch does).
// Warm-up absorbs one-time costs: lazy module loading, first-touch allocation, clock ramp-up.
template <typename F>
BenchResult bench_median(F&& fn, int warmup = 5, int samples = 21) {
  if (warmup < 0) warmup = 0;
  if (samples < 1) samples = 1;
  for (int i = 0; i < warmup; ++i) fn();
  CUDA_CHECK(cudaDeviceSynchronize());  // surfaces errors from the warm-up runs

  GpuTimer timer;
  std::vector<float> ms(samples);
  for (int i = 0; i < samples; ++i) {
    timer.start();
    fn();
    ms[i] = timer.stop_ms();
  }
  std::sort(ms.begin(), ms.end());
  BenchResult r;
  r.samples = samples;
  r.min_ms = ms.front();
  r.max_ms = ms.back();
  r.median_ms = samples % 2 ? ms[samples / 2] : 0.5f * (ms[samples / 2 - 1] + ms[samples / 2]);
  return r;
}

// Effective bandwidth: bytes the kernel must read + write, divided by time. 1 GB = 1e9 bytes.
inline double gb_per_s(double bytes, double ms) { return bytes / (ms * 1e-3) / 1e9; }

// Arithmetic throughput: floating-point operations divided by time (an FMA counts as 2).
inline double gflop_per_s(double flops, double ms) { return flops / (ms * 1e-3) / 1e9; }

// Theoretical peak DRAM bandwidth in GB/s from the memory clock and bus width the driver
// reports: 2 transfers per clock (double data rate) * clock * bus width in bytes.
// An estimate for "% of peak", not a measurement. Returns 0 if the driver reports nothing.
inline double peak_bandwidth_gbs(int device = 0) {
  int clock_khz = 0, bus_bits = 0;
  CUDA_CHECK(cudaDeviceGetAttribute(&clock_khz, cudaDevAttrMemoryClockRate, device));
  CUDA_CHECK(cudaDeviceGetAttribute(&bus_bits, cudaDevAttrGlobalMemoryBusWidth, device));
  return 2.0 * clock_khz * 1e3 * (bus_bits / 8.0) / 1e9;
}

// One aligned line per kernel. Pass bytes = 0 or flops = 0 to print "-" for that column.
inline void print_bench_header() {
  std::printf("%-16s %10s %10s %10s %10s %10s\n", "kernel", "median_ms", "min_ms", "max_ms",
              "GB/s", "GFLOP/s");
}

inline void print_bench(const char* name, const BenchResult& r, double bytes, double flops) {
  char bw[32] = "-", fl[32] = "-";
  if (bytes > 0) std::snprintf(bw, sizeof bw, "%.1f", gb_per_s(bytes, r.median_ms));
  if (flops > 0) std::snprintf(fl, sizeof fl, "%.1f", gflop_per_s(flops, r.median_ms));
  std::printf("%-16s %10.4f %10.4f %10.4f %10s %10s\n", name, r.median_ms, r.min_ms, r.max_ms,
              bw, fl);
}
