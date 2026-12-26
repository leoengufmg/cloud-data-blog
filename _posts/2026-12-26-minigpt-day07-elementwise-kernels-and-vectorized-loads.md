---
layout: post
title: "Element-wise kernels and vectorized loads"
description: "minigpt.cu adds the small kernels a transformer calls everywhere (add, scale, residual add), each with a scalar path and a float4 path that needs aligned memory."
date: 2026-12-26 07:00:00 -0300
lang: en
categories: [en]
series: minigpt-cuda
series_day: 7
domains: [Foundations]
tags: [cuda, gpu, llm, open-source]
---

Not every kernel in a GPT is a matrix multiply. Between the big ones sit tiny operations that touch every element once: add two tensors, multiply one by a constant, add a block's output back into the residual stream. Today minigpt.cu ships those three as element-wise kernels, each written twice: once with ordinary one-float loads and once with `float4` loads that move 16 bytes per instruction.

Below: where these operations show up in a transformer, why the kernels loop with a grid-stride pattern, how `float4` changes the memory traffic, and the one rule it brings with it, alignment.

<!--more-->

## Residual add and scaling

A GPT-2 block never replaces its input. It adds to it:

- `x = x + attn(ln_1(x))`
- `x = x + mlp(ln_2(x))`

The vector `x` that flows through all the blocks is the **residual stream**, and each block adds its contribution in place. The same addition shows up in the backward pass: the skip connection passes the incoming gradient through unchanged, so the gradient of `x` is accumulated with exactly the same "add this buffer into that one" operation. minigpt.cu exposes it as one call:

`src/kernels/elementwise.cuh`

```cpp
// x[i] += y[i]: the residual connection x = x + f(x), updated in place. The same call also
// accumulates a gradient, since the residual passes its gradient through unchanged.
void residual_add(float* x, const float* y, int64_t n,
                  ElementwisePath path = ElementwisePath::Auto);
```

Scaling is the other everyday operation: attention scores are multiplied by 1/√d, and when a training step is split into k micro-batches the accumulated gradients are multiplied by 1/k. Today's file has three operations:

| Call | **Computes** | **Bytes per element** |
| --- | --- | --- |
| **elementwise_add** | out = a + b | read 8, write 4 |
| **elementwise_scale** | out = s · x | read 4, write 4 |
| **residual_add** | x = x + y, in place | read 8, write 4 |

Each does **one** floating-point operation per element while moving 8 or 12 bytes. That ratio decides everything about their speed.

<div class="callout callout-key" markdown="1">
**Key idea.** An add does 1 FLOP per 12 bytes. A T4's datasheet lists about 8 TFLOPS FP32 and 320 GB/s, roughly 25 FLOPs per byte at the balance point, so these kernels are limited by memory bandwidth, never by arithmetic. The only goal is to move bytes as efficiently as possible.
</div>

## Grid-stride loops

Days 5 and 6 launched one thread per element: n elements, ⌈n / 256⌉ blocks. That works, but the grid grows with the data, and every thread does a single element before exiting. Today's kernels use a **grid-stride loop** instead: launch a fixed number of threads, and let each one walk the array in steps of the whole grid.

`src/kernels/elementwise.cu`

```cpp
template <typename Op>
__global__ void binary_scalar_kernel(float* out, const float* a, const float* b, int64_t n,
                                     Op op) {
  const int64_t stride = (int64_t)gridDim.x * blockDim.x;
  for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
    out[i] = op(a[i], b[i]);
}
```

In each iteration, the 32 threads of a warp still touch 32 consecutive floats, so every load is coalesced, exactly as in the one-thread-per-element version. What changes is the grid size, which now comes from the hardware rather than from n:

`src/kernels/elementwise.cu`

```cpp
unsigned int grid_for(int64_t items) {
  int dev = 0, sms = 0;
  CUDA_CHECK(cudaGetDevice(&dev));
  CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
  const int64_t want = (items + kBlock - 1) / kBlock;
  const int64_t cap = (int64_t)std::max(sms, 1) * kBlocksPerSm;
  return (unsigned int)std::max<int64_t>(1, std::min(want, cap));
}
```

Small arrays get one block per 256 elements, as before. Large arrays get at most 8 blocks per SM (320 blocks on a T4's 40 SMs), and each thread loops. Three things follow:

- **Any n works.** The loop condition `i < n` handles the last partial block; nothing depends on n fitting a 1D grid.
- **Less per-block overhead.** Fewer blocks are scheduled, and each thread amortizes its index math over many elements.
- **One kernel, two shapes.** The same code is correct with one block or a thousand, which the tests exploit.

The operation itself is a small functor (`AddOp`, `ScaleOp`) passed as a template argument, so `elementwise_add` and `residual_add` share one kernel, and the compiler inlines the add into the loop.

## float4 vectorized access

A scalar load moves 4 bytes per thread. CUDA's built-in `float4` type holds four floats in 16 bytes, and loading one through a `float4*` compiles to a single 128-bit load instruction. The vectorized kernel walks the array in groups of four:

`src/kernels/elementwise.cu`

```cpp
  const int64_t n4 = n / 4;  // whole float4 groups
  const float4* a4 = reinterpret_cast<const float4*>(a);
  const float4* b4 = reinterpret_cast<const float4*>(b);
  float4* out4 = reinterpret_cast<float4*>(out);
  for (int64_t i = tid; i < n4; i += stride) {
    float4 x = a4[i], y = b4[i];
    out4[i] = make_float4(op(x.x, y.x), op(x.y, y.y), op(x.z, y.z), op(x.w, y.w));
  }
  const int64_t j = n4 * 4 + tid;  // tail: 0 to 3 elements
  if (j < n) out[j] = op(a[j], b[j]);
```

A warp now requests 32 × 16 = 512 contiguous bytes per load instruction instead of 128. The total bytes are the same; what drops is the number of instructions: **a quarter of the loads, stores and loop iterations** for the same data. Each thread also has more bytes in flight per request, which helps hide the hundreds of cycles a trip to DRAM takes.

When n is not a multiple of 4, the last n % 4 elements do not fill a group. They form the **tail**, handled one float at a time by threads 0, 1 and 2. A worked example with n = 10:

<figure class="diagram" markdown="0">
<ol class="flow">
<li class="step-1"><strong>n4 = 10 / 4 = 2</strong><span>two float4 groups</span></li>
<li class="step-2"><strong>Group 0</strong><span>elements 0–3, one 16-byte load</span></li>
<li class="step-2"><strong>Group 1</strong><span>elements 4–7, one 16-byte load</span></li>
<li class="step-3"><strong>Tail</strong><span>elements 8 and 9, threads 0 and 1</span></li>
</ol>
<figcaption class="diagram-caption">The float4 path covers 4 · ⌊n / 4⌋ elements; a scalar tail of n % 4 elements finishes the array.</figcaption>
</figure>

Both paths perform exactly the same FP32 operation on each element, so they give **bit-identical** results; only the memory instructions differ.

<div class="callout callout-tip" markdown="1">
**Performance note.** For a pure streaming kernel, scalar coalesced loads already use full memory transactions, so the float4 gain comes from fewer instructions and more bytes in flight, and its size depends on the GPU. Expect the `vec4` rows to be as fast or faster than the `scalar` rows, not 4× faster. This is an expectation, not a measurement: the benchmark is there for you to check.
</div>

## Alignment requirements

A 16-byte load has one hard rule: its address must be a **multiple of 16**. A `float4` access to any other address is a misaligned access, and the kernel fails with a "misaligned address" error that leaves the CUDA context unusable for the rest of the process.

`cudaMalloc` returns pointers aligned to at least 256 bytes, so whole buffers are fine. Trouble starts with **offsets into a buffer**: a slice that begins 1, 2 or 3 floats in (4, 8 or 12 bytes), or row r of a matrix whose row length C is not a multiple of 4.

| Pointer | **Byte offset** | **float4 allowed** |
| --- | --- | --- |
| **buffer** | 0 | yes |
| **buffer + 1** | 4 | no |
| **buffer + 3** | 12 | no |
| **buffer + 4** | 16 | yes |
| **row r, C = 771** | 3,084 · r | only when r is a multiple of 4 |

So the library checks before choosing a path. With the default `ElementwisePath::Auto`, it uses `float4` only when every pointer is aligned and falls back to the scalar kernel otherwise. Asking for `Vec4` explicitly on a misaligned pointer is a caller bug, and the host function stops with a clear message instead of letting the GPU fault:

`src/kernels/elementwise.cu`

```cpp
bool use_vec4(ElementwisePath path, std::initializer_list<const void*> ptrs, const char* who) {
  bool aligned = true;
  for (const void* p : ptrs) aligned = aligned && is_vec4_aligned(p);
  if (path == ElementwisePath::Vec4 && !aligned) {
    std::fprintf(stderr, "%s: the Vec4 path needs 16-byte aligned pointers\n", who);
    std::exit(EXIT_FAILURE);
  }
  return path == ElementwisePath::Vec4 || (path == ElementwisePath::Auto && aligned);
}
```

The size n plays no part in this decision: the tail takes care of n % 4. Only the **addresses** matter.

<div class="callout callout-trap" markdown="1">
**Common trap.** Casting a `float*` to `float4*` because "the buffer came from cudaMalloc". The base pointer is aligned, but `ptr + offset` may not be, and the bug only appears for some offsets or row lengths. Check the address you actually load from.
</div>

## How it's tested

The CPU reference in `ref/elementwise_ref.hpp` is one plain loop per operation. Because each output is a single FP32 add or multiply, which IEEE 754 rounds the same way on the CPU and the GPU, every comparison is **bit-exact**: there is no sum of many terms and no order to change, so the tolerance is zero.

Each case also puts the arrays inside larger buffers with 5 guard floats past the end and, for offset cases, floats before the start. Every float outside the n outputs must come back unchanged, so a tail that writes one element too far fails the test.

| Test | **Case** | **Pass condition** |
| --- | --- | --- |
| **sizes/** | 3 ops × scalar, vec4, auto; 15 sizes from 1 to 3,000,001 | Bit-exact; guards untouched |
| **align/** | cudaMalloc pointer + 0 to 4 floats | Aligned only at +0 and +4 |
| **offset/** | Offsets 1–3 floats, all or only one pointer; offset 4 | Auto falls back; bit-exact |
| **inplace/, residual/** | out = input; residual add called 3 times | Bit-exact vs reference |
| **empty/** | n = 0 with null pointers | No launch, no error |

The sizes include n = 1, 2 and 3, where the float4 path has no full group and only the tail runs, and n = 3,000,001, large enough that every thread runs several grid-stride iterations.

## Run it yourself

The pipeline that ships this series has no GPU: this code was **compiled and reviewed, but not yet run on a GPU**. In a fresh Colab or Kaggle notebook with a T4:

```bash
!git clone https://github.com/leoengufmg/cloud-data-blog.git
%cd cloud-data-blog/projects/minigpt-cuda
!cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
!ctest --test-dir build --output-on-failure
!./build/test_elementwise
!./build/bench_elementwise
```

`ctest` should now report seven tests as passed. `test_elementwise` prints one `PASS` or `FAIL` line per group (for example `sizes/add/vec4` and `offset/residual/auto`) and ends with `ALL PASS`.

`bench_elementwise` prints the GPU name and its peak bandwidth, then seven `check/` lines, then one timing row per kernel: `add scalar`, `add vec4`, `add auto +1`, `scale scalar`, `scale vec4`, `resid scalar`, `resid vec4`.

Read **median_ms** and **GB/s**. Compare each `scalar` row with the `vec4` row of the same operation, then `add auto +1` (misaligned, so scalar) with `add scalar`. Compare all GB/s values with the peak on the first line. The GFLOP/s column is there to show how little arithmetic these kernels do. Run it twice before trusting the numbers.

The code is on GitHub: [`src/kernels/elementwise.cu`](https://github.com/leoengufmg/cloud-data-blog/blob/main/projects/minigpt-cuda/src/kernels/elementwise.cu), [`ref/elementwise_ref.hpp`](https://github.com/leoengufmg/cloud-data-blog/blob/main/projects/minigpt-cuda/ref/elementwise_ref.hpp), [`tests/test_elementwise.cu`](https://github.com/leoengufmg/cloud-data-blog/blob/main/projects/minigpt-cuda/tests/test_elementwise.cu) and [`bench/bench_elementwise.cu`](https://github.com/leoengufmg/cloud-data-blog/blob/main/projects/minigpt-cuda/bench/bench_elementwise.cu).

## Key takeaways

- Element-wise kernels are **memory-bound**: one FLOP per 8 to 12 bytes.
- The residual stream is updated **in place**; the same add accumulates its gradient.
- A **grid-stride loop** decouples grid size from n.
- `float4` cuts **load and store instructions** by 4×; the tail covers n % 4.
- float4 needs **16-byte aligned addresses**; check offsets, not just buffers.

## Next

Day 8 starts the core kernels with the operation at the heart of every layer: a naive matrix multiply, one thread per output, measured in GFLOP/s.
