---
layout: post
title: "A test and benchmark harness for kernels"
description: "minigpt.cu gets the tools every later kernel will be judged by: CPU reference checks with justified tolerances, CUDA event timing with warm-up and median, and GB/s and GFLOP/s reports."
date: 2026-12-22 07:00:00 -0300
lang: en
categories: [en]
series: minigpt-cuda
series_day: 3
domains: [Foundations]
tags: [cuda, gpu, llm, open-source]
---

Over the next weeks minigpt.cu will gain matrix multiplies, LayerNorm, softmax and attention, each in several versions that should be both **correct** and **faster** than the last. Today's feature is the yardstick for both claims: a small harness that checks a kernel against a CPU reference, times it properly with CUDA events, and reports throughput in GB/s and GFLOP/s.

Below: how to compare GPU output with a CPU loop, how to choose a tolerance you can defend, why timing a GPU needs warm-up and a median, and how to turn milliseconds into numbers you can compare with the hardware's limits.

<!--more-->

## Comparing against CPU references

Every kernel in this project has a **CPU reference**: a plain, sequential loop that computes the same thing in the most obvious way. The reference is deliberately boring. If it used the kernel's tricks (tiling, shuffles, fused steps), a bug in the trick could hide in both. Since Day 0, `ref/testing.hpp` provides `all_close`, which compares two vectors element by element and prints the largest error it saw.

The rule for benchmarks is stricter than "have a test somewhere": a benchmark **checks before it times**. Today's `bench/bench_smoke.cu` has three tiny kernels with known costs, and it refuses to print a single timing if any of them disagrees with its reference:

`bench/bench_smoke.cu`

```cpp
  copy_kernel<<<grid, kBlock>>>(dx.data(), dz.data(), n);
  CUDA_CHECK_LAUNCH();
  ok &= all_close(download(dz), x, 0.f, 0.f, "check/copy");  // a copy must be exact

  // The GPU may fuse a * x + y into one FMA (one rounding) while the CPU rounds twice.
  // |a*x + y| <= 2.7 here, where one FP32 ulp is 2.4e-7, so 1e-6 covers that difference.
  saxpy_kernel<<<grid, kBlock>>>(a, dx.data(), dy.data(), dz.data(), n);
  CUDA_CHECK_LAUNCH();
  for (int i = 0; i < n; ++i) want[i] = a * x[i] + y[i];
  ok &= all_close(download(dz), want, 1e-6f, 1e-6f, "check/saxpy");
```

The input has 16,777,223 elements (2²⁴ + 7): far larger than a T4's 4 MB L2 cache, and not a multiple of the 256-thread block, so the bounds check in the last block is exercised too.

<div class="callout callout-key" markdown="1">
**Key idea.** A fast wrong kernel is worse than a slow right one, because it looks like progress. Check first, then time, in the same program.
</div>

## Choosing tolerances

GPU and CPU results rarely match bit for bit, and that is usually not a bug. FP32 has a 24-bit significand, so one rounding step can be off by up to half a **unit in the last place** (ulp), and the machine epsilon is 2⁻²³ ≈ 1.19e-7.

Results differ when the two sides round **different sequences of operations**: the GPU compiler fuses `a * x + y` into one fused multiply-add (one rounding) where the CPU may round the product and the sum separately, and CUDA's `logf` or `sinf` are not the same functions as the host's math library.

So a tolerance is a small error analysis, written down next to the check. In `all_close` an element passes when `|got − want| ≤ atol + rtol · |want|`. The three checks in the smoke benchmark show the three typical cases:

| Check | **Why the results can differ** | **Tolerance** |
| --- | --- | --- |
| **copy** | They cannot: no arithmetic | 0 (exact) |
| **saxpy** | FMA vs separate multiply and add: about 1 ulp of a value ≤ 2.7 | 1e-6 absolute and relative |
| **fma_chain** | Both sides use correctly rounded FMA in the same order | 0 (exact) |
| **A sum of K terms** (later days) | Rounding errors accumulate: about √K · ε typical, K · ε worst case | Scale with K, justify in a comment |

The `fma_chain` case shows a useful trick: when the kernel calls `fmaf` explicitly and the reference calls `std::fma`, both compute every step with a single, correctly rounded operation, so 256 steps in a row still agree exactly.

<div class="callout callout-trap" markdown="1">
**Common trap.** Raising a tolerance until the test passes. If the error is larger than your analysis predicts, the analysis or the kernel is wrong; a looser tolerance only hides which one.
</div>

## Timing with CUDA events

A kernel launch is **asynchronous**: `<<<grid, block>>>` queues the work and returns to the CPU right away. A host clock around a launch measures how long it took to queue the kernel, not to run it.

CUDA events fix that: an event is recorded into the GPU's stream, and `cudaEventElapsedTime` reports the time between two events on the GPU's own timeline, with a resolution of about half a microsecond. The `GpuTimer` class from Day 0 wraps exactly that.

One measurement is still not enough. The first launch of a kernel can pay one-time costs: since CUDA 12.2, modules are loaded lazily on first use by default, and the GPU may still be raising its clocks. Later runs vary with clock changes and other work on the machine. The harness runs a few **untimed warm-up** calls, then times each of N calls on its own and keeps the **median**:

`ref/bench.hpp`

```cpp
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
```

The median ignores a few slow outliers, which a mean would not. The result also keeps the **min**, close to the best the hardware did, and the **max**: when the max is far above the median, the runs were noisy and the numbers deserve a second look before anyone quotes them.

<figure class="diagram" markdown="0">
<ol class="flow">
<li class="step-1"><strong>Check</strong><span>GPU output vs CPU reference, justified tolerance</span></li>
<li class="step-2"><strong>Warm up</strong><span>5 untimed runs, then synchronize</span></li>
<li class="step-2"><strong>Time</strong><span>21 runs, each between two CUDA events</span></li>
<li class="step-3"><strong>Summarize</strong><span>Sort, keep median, min and max</span></li>
<li class="step-3"><strong>Report</strong><span>GB/s and GFLOP/s from the median</span></li>
</ol>
<figcaption class="diagram-caption">The order matters: nothing is timed until the output is known to be right.</figcaption>
</figure>

## Reporting GB/s and GFLOP/s

Milliseconds alone do not say whether a kernel is good. Throughput does, because it can be compared with the hardware's limits. Two numbers cover almost every kernel in a GPT:

- **Effective bandwidth** = bytes the kernel must read and write ÷ time. Count the minimum traffic (each input read once, each output written once), not what the hardware happened to move.
- **Arithmetic throughput** = floating-point operations ÷ time, with a fused multiply-add counted as 2.

`ref/bench.hpp`

```cpp
// Effective bandwidth: bytes the kernel must read + write, divided by time. 1 GB = 1e9 bytes.
inline double gb_per_s(double bytes, double ms) { return bytes / (ms * 1e-3) / 1e9; }

// Arithmetic throughput: floating-point operations divided by time (an FMA counts as 2).
inline double gflop_per_s(double flops, double ms) { return flops / (ms * 1e-3) / 1e9; }
```

The ratio of the two, FLOPs per byte, is the **arithmetic intensity**, and it tells you which limit applies. For the three smoke kernels it can be worked out before running anything (n elements of 4 bytes each):

| Kernel | **Bytes moved** | **FLOPs** | **FLOPs per byte** |
| --- | --- | --- | --- |
| **copy** | 8n (read x, write y) | 0 | 0 |
| **saxpy** | 12n (read x and y, write z) | 2n | 0.17 |
| **fma_chain** | 8n | 512n (256 FMAs) | 64 |

A T4's datasheet lists 320 GB/s of memory bandwidth and 8.1 TFLOPS of FP32, so it needs about 8,100 ÷ 320 ≈ 25 FLOPs per byte before arithmetic, not memory, becomes the limit. Copy and saxpy are far below that and should be judged in GB/s; `fma_chain` is well above it and should be judged in GFLOP/s. A matrix multiply, from Day 8, can land on either side depending on how it reuses data.

For the bandwidth side the harness also estimates the theoretical peak from what the driver reports, so each run prints its own reference point:

`ref/bench.hpp`

```cpp
inline double peak_bandwidth_gbs(int device = 0) {
  int clock_khz = 0, bus_bits = 0;
  CUDA_CHECK(cudaDeviceGetAttribute(&clock_khz, cudaDevAttrMemoryClockRate, device));
  CUDA_CHECK(cudaDeviceGetAttribute(&bus_bits, cudaDevAttrGlobalMemoryBusWidth, device));
  return 2.0 * clock_khz * 1e3 * (bus_bits / 8.0) / 1e9;
}
```

<div class="callout callout-tip" markdown="1">
**Performance note.** Theoretical peak is a ceiling, not a target. Even a plain copy usually lands somewhat below it, so judge an optimized kernel against the copy measured on the same GPU, not against the datasheet.
</div>

## How it's tested

The harness is exercised by `bench/bench_smoke.cu`, which is built by the same CMake glob as every other `bench/bench_*.cu` file. Its correctness checks run before any timing, and the program exits with an error if one fails. The `fma_chain` reference costs 256 FMAs per element on the CPU, so it checks every 97th element plus the last 300 (which include the partial last block) instead of all 16.8 million.

| Check | **CPU reference** | **Elements checked** | **Tolerance** |
| --- | --- | --- | --- |
| **check/copy** | The input itself | All 16,777,223 | Exact |
| **check/saxpy** | `a * x[i] + y[i]` loop | All 16,777,223 | 1e-6 abs + 1e-6 rel: several ulp |
| **check/fma_chain** | 256 × `std::fma` loop | About 173,000 (every 97th + last 300) | Exact: same correctly rounded steps |

The existing tests (`test_smoke`, `test_tensor`, `test_init`) are unchanged, and `ctest` does not run benchmarks, so the test suite stays fast.

## Run it yourself

The pipeline that ships this series has no GPU: this code was **compiled and reviewed, but not yet run on a GPU**. Every `.cu` file is compiled to PTX for sm_75 and sm_86 with clang and NVIDIA's headers. In a fresh Colab or Kaggle notebook with a T4:

```bash
!git clone https://github.com/leoengufmg/cloud-data-blog.git
%cd cloud-data-blog/projects/minigpt-cuda
!cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
!ctest --test-dir build --output-on-failure
!./build/bench_smoke
```

`ctest` should report its three tests as passed. `bench_smoke` prints the GPU's name and the theoretical peak bandwidth on its first line, then three `check/` lines that should all read `PASS`, then a table with one row per kernel: `median_ms`, `min_ms`, `max_ms`, `GB/s` and `GFLOP/s`. What to look at:

- **copy GB/s** next to the peak on the first line: this is the practical bandwidth of your GPU, the reference for every memory-bound kernel to come.
- **saxpy GB/s** should be close to copy's, because both are limited by memory.
- **fma_chain GFLOP/s** next to the FP32 figure on your GPU's datasheet.
- **max_ms vs median_ms**: if they are far apart, run it again before trusting the numbers.

If you run it, I would like to hear what you got, especially copy's GB/s as a fraction of the printed peak.

The full code is on GitHub: [`ref/bench.hpp`](https://github.com/leoengufmg/cloud-data-blog/blob/main/projects/minigpt-cuda/ref/bench.hpp), [`bench/bench_smoke.cu`](https://github.com/leoengufmg/cloud-data-blog/blob/main/projects/minigpt-cuda/bench/bench_smoke.cu) and the [README](https://github.com/leoengufmg/cloud-data-blog/blob/main/projects/minigpt-cuda/README.md) section on running tests and benchmarks.

## Key takeaways

- A benchmark **checks against the CPU reference first**, then times.
- A tolerance is a **written error analysis**, not a knob to turn.
- Async launches: time with **CUDA events**, not host clocks.
- **Warm up**, time each run, report the **median** (and look at the max).
- Report **GB/s or GFLOP/s**, as arithmetic intensity dictates.

## Next

Day 4 turns to data: a character-level tokenizer that writes train and validation token files, and a loader that samples random (B, T) batches for training.
