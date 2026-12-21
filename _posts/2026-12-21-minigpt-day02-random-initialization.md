---
layout: post
title: "Random initialization on the GPU"
description: "minigpt.cu learns to fill tensors with random weights: a stateless, counter-based RNG in a CUDA kernel for uniform and normal (Box-Muller) init, reproducible from a seed."
date: 2026-12-21 07:00:00 -0300
lang: en
categories: [en]
series: minigpt-cuda
series_day: 2
domains: [Foundations]
tags: [cuda, gpu, llm, open-source]
---

Yesterday minigpt.cu got a `Tensor` type. Today it gets something to put in it: random numbers, generated on the GPU. A GPT starts life as millions of random weights, and both their **scale** and their **reproducibility** matter. Below: why initialization matters, how a kernel can make random numbers without any per-thread state, how uniform values become normal ones, and how a single seed makes a run repeatable.

<!--more-->

## Why initialization matters

If every weight in a layer started at the same value, every neuron in it would compute the same output and receive the same gradient, and they would stay identical forever. Random initialization **breaks that symmetry**. Its **scale** matters just as much.

Take a linear layer with `fan_in` inputs and weights drawn independently with standard deviation σ. If the inputs have variance v, each output has variance `fan_in · σ² · v`. With GPT-2's hidden size of 768:

| Weight std σ | **fan_in · σ²** | **Output std for unit-variance input** |
| --- | --- | --- |
| **1.0** | 768 | about 27.7 (explodes layer after layer) |
| **0.02** | 0.31 | about 0.55 |
| **1 / √768 ≈ 0.036** | 1.0 | 1.0 (variance preserved) |

GPT-2 and nanoGPT draw most weights from a normal distribution with σ = 0.02, and LayerNorm and residual scaling keep activations in range from there. Whatever the exact scheme, the kernel needs two things: **normal samples with a chosen mean and std**, and **uniform samples in a chosen range** (useful for tests and some other schemes).

<div class="callout callout-key" markdown="1">
**Key idea.** Random init has two jobs: break symmetry between neurons, and set the scale of activations and gradients at step zero. The distribution's std is a design decision, not a detail.
</div>

## Counter-based RNG in a kernel

The textbook random generator is **stateful**: a state goes in, a number and a new state come out. That works for one CPU thread, but on a GPU 100,000 threads would each need their own state, seeded and stored in memory. cuRAND's default generators work that way, with a setup call per thread.

minigpt.cu uses a **counter-based** generator instead: the random bits for element `i` are a pure function of `(seed, i)`. No state, no setup, no memory traffic beyond the output. The function here is **SplitMix64** (Steele, Lea and Flood, 2014), whose i-th output can be computed directly instead of by stepping i times:

`src/kernels/init.cu`

```cpp
__device__ inline uint64_t mix64(uint64_t z) {
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return z ^ (z >> 31);
}

// 64 random bits for counter i of a seed's stream: output i of SplitMix64
// started from mix64(seed), computed directly instead of by stepping i times.
__device__ inline uint64_t rng_bits(uint64_t seed, uint64_t i) {
  return mix64(mix64(seed) + (i + 1) * 0x9E3779B97F4A7C15ull);
}
```

SplitMix64's state just adds a fixed odd constant γ (derived from the golden ratio) at every step, so after i + 1 steps it equals the start plus (i + 1)·γ, wrapping modulo 2⁶⁴. The finalizer `mix64` then scrambles the bits so that neighboring counters produce unrelated outputs. It is a well-studied, fast generator, good enough for initialization and tests, though not for cryptography.

<figure class="diagram" markdown="0">
<ol class="flow">
<li class="step-1"><strong>(seed, i)</strong><span>Seed of the tensor, logical element index</span></li>
<li class="step-2"><strong>rng_bits</strong><span>mix64(mix64(seed) + (i + 1)·γ): 64 bits</span></li>
<li class="step-2"><strong>to_unit</strong><span>Top 24 bits → exact float in [0, 1)</span></li>
<li class="step-3"><strong>Distribution</strong><span>Uniform: scale and shift. Normal: Box-Muller</span></li>
<li class="step-3"><strong>Write</strong><span>Store at offset_of(i) in the Tensor view</span></li>
</ol>
<figcaption class="diagram-caption">Every element is computed independently from the seed and its own index.</figcaption>
</figure>

<div class="callout callout-tip" markdown="1">
**Performance note.** NVIDIA GPUs build 64-bit integer multiplies out of several 32-bit instructions, so each `mix64` is not free. Initialization runs once per training run, so this is not worth optimizing; Day 3's harness is where the tools to measure this on a real GPU arrive.
</div>

## Normal and uniform init

A float has a 24-bit significand, so the kernel keeps the top 24 random bits and scales them by 2⁻²⁴. Every value k / 2²⁴ is exactly representable, which gives a uniform `u` in [0, 1) with no rounding bias. Uniform init is then one multiply-add per element, `lo + (hi - lo) * u`.

For normal samples the kernel uses the **Box-Muller transform**: from two independent uniforms u1 in (0, 1] and u2 in [0, 1),

- z0 = √(−2 ln u1) · cos(2π u2)
- z1 = √(−2 ln u1) · sin(2π u2)

are two independent standard normal samples. One thread handles one pair of elements, so both outputs of the transform are used and no samples are wasted:

`src/kernels/init.cu`

```cpp
__global__ void normal_kernel(Tensor t, uint64_t seed, float mean, float std, int64_t n) {
  int64_t p = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  int64_t i = 2 * p;
  if (i >= n) return;
  float u1 = to_unit(rng_bits(seed, (uint64_t)i)) + 0x1p-24f;  // (0, 1]: log(u1) is finite
  float u2 = to_unit(rng_bits(seed, (uint64_t)i + 1));          // [0, 1)
  float r = sqrtf(-2.0f * logf(u1));
  float theta = 6.2831853f * u2;
  t.data[t.offset_of(i)] = mean + std * (r * cosf(theta));
  if (i + 1 < n) t.data[t.offset_of(i + 1)] = mean + std * (r * sinf(theta));
}
```

Two details matter. Adding 2⁻²⁴ shifts u1 into (0, 1], so `logf` never sees zero. And the second write is guarded, because an odd-sized tensor ends in the middle of a pair.

| Function | **Input bits** | **Output** |
| --- | --- | --- |
| **init_uniform** | Counter i | lo + (hi − lo) · u, in [lo, hi] |
| **init_normal** | Counters 2p and 2p + 1 | mean + std · z, for both elements of the pair |

<div class="callout callout-trap" markdown="1">
**Common trap.** With 24-bit uniforms, the smallest u1 is 2⁻²⁴, so |z| never exceeds √(48 ln 2) ≈ 5.77. A true normal goes beyond that with probability of roughly one in a hundred million: irrelevant for weights, but worth knowing before reusing this generator for tail-sensitive statistics.
</div>

## Reproducibility with seeds

Because element `i` depends only on `(seed, i)`, the output does not depend on the block size, the number of blocks, or the order in which threads run. It does not even depend on how many elements are written: the first 1,001 values of a million-element tensor are the same as a 1,001-element tensor with the same seed, and the test checks exactly that.

The index `i` is the **logical** row-major index, written through `offset_of`, so initializing a transposed view gives the same sequence in the view's order as initializing a contiguous tensor of that shape. The public API is two functions:

`src/kernels/init.cuh`

```cpp
// Fills the view with values uniform in [lo, hi] (hi itself only through float rounding).
void init_uniform(Tensor t, uint64_t seed, float lo, float hi);

// Fills the view with normal samples N(mean, std^2) via Box-Muller.
// Samples are truncated at about 5.77 standard deviations (24-bit uniforms).
void init_normal(Tensor t, uint64_t seed, float mean, float std);
```

What "reproducible" means here, precisely:

| Same seed, and… | **Result** |
| --- | --- |
| **Same build, run again** | Bit-identical |
| **Different grid, size or view** | Bit-identical per logical element |
| **CPU reference vs GPU** | Equal up to a few ulp (different `log`, `sin`, `cos`) |
| **Different compiler flags** | May differ in the last bits (for example with fast math) |

Give each parameter tensor its own seed. Two tensors initialized with the same seed get identical values, which quietly brings back the symmetry the random init was meant to break.

## How it's tested

The CPU reference in `ref/init_ref.hpp` is a classic **sequential** SplitMix64: it keeps a state and adds the constant at every step. The GPU computes each output directly from its counter, so agreement checks the jump-ahead formula as well as the bits-to-float conversion:

`ref/init_ref.hpp`

```cpp
  uint64_t next() {
    state += 0x9E3779B97F4A7C15ull;
    return finalize(state);
  }
```

`tests/test_init.cu` runs on 1,000,003 elements (odd, and not a multiple of the 256-thread block). Statistical checks use fixed seeds, so they are deterministic rather than flaky.

| Test | **What it checks** | **Tolerance** |
| --- | --- | --- |
| **uniform/ and normal/matches ref** | GPU equals the sequential CPU generator | 1e-6 (uniform), 1e-5 (normal): a few ulp of FMA and libm differences |
| **seed/** | Same seed bitwise equal; different seeds under 0.1% equal values | Exact |
| **stats/** | Mean and std for U(−1, 1), N(0, 1) and N(0.5, 0.02); range and finiteness | 0.005 σ: 5 standard errors of the mean at N = 1M |
| **counter/prefix** | 1,001-element tensor equals the first 1,001 of the 1M | Exact |
| **edge/ and view/** | n = 1, n = 257, and a transposed (3, 37, 11) view | Same as the ref checks |

## Run it yourself

The pipeline that ships this series has no GPU: this code was **compiled and reviewed, but not yet run on a GPU**. Device code is compiled to PTX for sm_75 and sm_86 with clang and NVIDIA's headers. In a fresh Colab or Kaggle notebook with a T4:

```bash
!git clone https://github.com/leoengufmg/cloud-data-blog.git
%cd cloud-data-blog/projects/minigpt-cuda
!cmake -B build && cmake --build build -j
!ctest --test-dir build --output-on-failure
!./build/test_init
```

`ctest` now runs three tests (`test_init`, `test_smoke`, `test_tensor`) and should report all of them as passed. Running `test_init` directly prints one line per case. The reference checks print `PASS` with a small `max_err`; the three `stats/` mean-and-std lines also print the measured values next to the targets, which is the part worth looking at. The last line should read `ALL PASS`.

If you run it, I would like to hear what you got, especially the `max_err` of the normal check on your GPU.

The full code is on GitHub: [`src/kernels/init.cu`](https://github.com/leoengufmg/cloud-data-blog/blob/main/projects/minigpt-cuda/src/kernels/init.cu), [`ref/init_ref.hpp`](https://github.com/leoengufmg/cloud-data-blog/blob/main/projects/minigpt-cuda/ref/init_ref.hpp) and [`tests/test_init.cu`](https://github.com/leoengufmg/cloud-data-blog/blob/main/projects/minigpt-cuda/tests/test_init.cu).

## Key takeaways

- Random init **breaks symmetry**; its **std sets the scale** of every activation.
- A **counter-based RNG** needs no per-thread state: bits = f(seed, i).
- Top **24 bits** give an exact, unbiased float in [0, 1).
- **Box-Muller** turns two uniforms into two normals, one thread per pair.
- Same seed means **identical values**, whatever the grid size or view.
- Tests check against a **sequential CPU generator** and 1M-sample stats.

## Next

Day 3 builds the test and benchmark harness: CPU comparisons with justified tolerances, timing with CUDA events, and helpers that report GB/s and GFLOP/s.
