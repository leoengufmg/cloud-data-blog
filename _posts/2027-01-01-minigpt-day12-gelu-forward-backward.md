---
layout: post
title: "GELU activation: forward and backward"
description: "minigpt.cu gets its MLP nonlinearity: GELU with GPT-2's tanh approximation, its derivative, a form that stays accurate in the negative tail, and a fused bias."
date: 2027-01-01 07:00:00 -0300
lang: en
categories: [en]
series: minigpt-cuda
series_day: 12
domains: [Core kernels]
tags: [cuda, gpu, llm, open-source]
---

A stack of matrix multiplies is still one matrix multiply: without a nonlinearity between them, a GPT's MLP could not learn anything a single linear layer could not. Today minigpt.cu gets that nonlinearity, the **GELU activation**, forward and backward, with the tanh approximation GPT-2 uses.

Below: why GPT uses GELU instead of ReLU, how the tanh approximation works and why its textbook form loses precision for negative inputs, how to derive the backward pass, and what fusing the bias add into the same kernel saves in memory traffic.

<!--more-->

## Why GELU

Each transformer block has an MLP: a linear layer from C to 4C features, an activation, and a linear layer back to C. In GPT-2 small that is 768 → 3,072 → 768, and the activation is GELU, the Gaussian Error Linear Unit:

GELU(x) = x · Φ(x)

Φ is the standard normal CDF. Large positive inputs pass almost unchanged, large negative ones go to zero, and inputs near zero are scaled smoothly in between.

ReLU, max(0, x), does the same thing with a hard corner at 0. The table shows the difference, with GELU values from the tanh approximation used below:

| x | **ReLU** | **GELU** | **GELU′** |
| --- | --- | --- | --- |
| **−3** | 0 | −0.0036 | −0.0116 |
| **−1** | 0 | −0.1588 | −0.0830 |
| **−0.5** | 0 | −0.1543 | 0.1326 |
| **0** | 0 | 0 | 0.5 |
| **1** | 1 | 0.8412 | 1.0830 |
| **3** | 3 | 2.9964 | 1.0116 |

GELU is smooth, so its gradient changes gradually instead of jumping from 0 to 1, and negative inputs keep a small, nonzero gradient, so a unit that goes negative can still be pushed back. GELU dips to about −0.17 near x = −0.75 and its gradient is negative left of that point.

<div class="callout callout-key" markdown="1">
**Key idea.** The activation is what makes depth useful. Without it, W₂ · (W₁ · x) is just (W₂ · W₁) · x: two layers collapse into one.
</div>

## The tanh approximation

Φ needs the error function, erf. The GELU paper also gave a cheaper approximation built from tanh, and GPT-2 was trained with it, so minigpt.cu uses the same one to match GPT-2's behavior. The header states it:

`src/kernels/gelu.cuh`

```cpp
// GELU activation, forward and backward, with the tanh approximation GPT-2 uses:
//   gelu(x) = 0.5 * x * (1 + tanh(u)),   u = sqrt(2 / pi) * (x + 0.044715 * x^3)
```

The cubic term bends tanh to follow the normal CDF. Evaluated in double precision on a grid of step 1e-4, the approximation stays within about 4.7e-4 of the exact x · Φ(x), with the largest gap near x = −2.7.

Written this way, though, the formula has a numerical problem in FP32. For negative x, tanh(u) approaches −1, and **1 + tanh(u) subtracts two numbers that are almost equal**.

Just below 1, consecutive floats are 2⁻²⁴ ≈ 6e-8 apart, so a tanh result that is rounded correctly can still be off by up to 3e-8. That error survives the addition unchanged, while the sum itself shrinks:

| x | **1 + tanh(u)** | **Relative error from 3e-8** |
| --- | --- | --- |
| **−3** | 2.4e-3 | 0.001% |
| **−4** | 3.5e-5 | 0.09% |
| **−5** | 9.2e-8 | 33% |

At x = −5, the true value of 1 + tanh(u) is barely above one float step, and GELU can be off by a third.

The fix is an exact identity from the definition of tanh:

0.5 · (1 + tanh(u)) = 1 / (1 + e^(−2u))

The right side is a sigmoid of 2u, and it has no subtraction. For negative x, e^(−2u) is large and the division keeps full relative precision. The kernel uses this form:

`src/kernels/gelu.cu`

```cpp
__device__ __forceinline__ float gelu_value(float x) {
  const float u = kSqrt2OverPi * x * (1.f + kCubic * x * x);
  const float s = 1.f / (1.f + expf(-2.f * u));  // e = inf -> s = 0; e = 0 -> s = 1
  return s == 0.f ? 0.f : x * s;  // -inf gives 0, not -inf * 0; NaN stays NaN
}
```

The extremes take care of themselves. For x above about 5, e^(−2u) is below 2⁻²⁴, so 1 + e rounds to 1, s is exactly 1 and GELU(x) returns x. For x below about −10, expf overflows to infinity, s is 0, and the result is 0.

The `s == 0` test returns that 0 without computing x · 0, so even an input that has overflowed to −∞, such as a huge x plus a huge bias, gives 0 instead of NaN. A NaN input still gives NaN, so a diverged run stays visible.

<div class="callout callout-trap" markdown="1">
**Common trap.** An absolute error of 1e-7 rarely hurts training, so the textbook form seems fine. It shows up in tests: a relative tolerance fails in the negative tail and invites loosening it everywhere. The sigmoid form costs nothing extra.
</div>

## Deriving the backward

The backward pass gets dout = ∂L/∂out and must return dx = GELU′(x) · dout, one element at a time. Write GELU(x) = x · s(x) with s = 0.5 · (1 + tanh(u)). The product rule gives:

GELU′(x) = s + x · s′(x)

The derivative of tanh is 1 − tanh², so s′ = 0.5 · (1 − tanh²(u)) · u′. With u′ = √(2/π) · (1 + 3 · 0.044715 · x²) from the definition of u, and 1 − tanh² = (1 − tanh)(1 + tanh) = 4 · s · (1 − s), this becomes:

GELU′(x) = s + 2 · x · u′ · s · (1 − s)

The same subtraction hides in 1 − s, now for **positive** x where s is close to 1. The identity helps again. With e = e^(−2u) and s = 1 / (1 + e), the difference 1 − s equals e · s, so s · (1 − s) = e · s · s, with no subtraction at all:

`src/kernels/gelu.cu`

```cpp
  const float e = expf(-2.f * u);
  const float s = 1.f / (1.f + e);
  // e is 0 or inf only when |x| > 10. The second term is then below 1e-30, but x * du can
  // overflow to inf and inf * 0 is NaN, so the term is set to 0 without computing it.
  // Where e is finite and nonzero, |x * du| stays below about 145: nothing overflows.
  const bool finite_e = e > 0.f && e <= FLT_MAX;
  const float t = finite_e ? 2.f * x * du * (e * s * s) : 0.f;  // e * s * s = s * (1 - s)
  return s + t;
```

The guard matters. For x = 1e19, x² is still finite, so u′ is about 1e37 and 2 · x · u′ overflows to infinity. Times a zero e · s · s that is NaN, which would spread through every later gradient. Skipping the term gives exactly 1 or 0, the true limits.

<div class="callout callout-key" markdown="1">
**Key idea.** The backward pass needs the forward pass's **input** x, not its output. The forward pass must keep the pre-activation for every MLP: for GPT-2 small with 8 × 1,024 tokens, that is 100.7 MB per layer, 1.2 GB for all 12.
</div>

## Fusing with bias

In an MLP the activation follows a linear layer: GELU(x · W + b). The bias can be added in the matmul's last step, as Day 8's `matmul_forward` does, or in a separate pass. When the product comes without its bias, a separate bias-add kernel followed by GELU would read and write the whole activation twice. `gelu_bias_forward` adds the bias in the same pass:

`src/kernels/gelu.cu`

```cpp
template <bool kBias>
__global__ void gelu_forward_kernel(float* out, const float* x, const float* bias, int64_t n,
                                    int64_t cols) {
  const int64_t stride = (int64_t)gridDim.x * blockDim.x;
  for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
    const float v = kBias ? x[i] + bias[i % cols] : x[i];
    out[i] = gelu_value(v);
  }
}
```

The template parameter compiles two kernels from one source; the plain one has no modulo and no bias load. It is Day 7's grid-stride loop, and the 12 KB bias is served from cache after the first reads.

| Version | **Passes** | **Bytes per element** |
| --- | --- | --- |
| **Bias add, then GELU** | 2 | 16 (read, write, read, write) |
| **Fused forward** | 1 | 8 (read x, write out) |
| **Fused backward** | 1 | 12 (read x and dout, write dx) |

The backward of the fused version computes dx = GELU′(x + b) · dout. That dx is also the gradient of the pre-activation x + b, so the bias gradient is its column sum, which Day 11's `matmul_bias_backward` already computes. No second reduction kernel is needed.

<figure class="diagram" markdown="0">
<ol class="flow">
<li class="step-1"><strong>x · W</strong><span>matmul, no bias</span></li>
<li class="step-2"><strong>GELU(· + b)</strong><span>one fused pass</span></li>
<li class="step-3"><strong>dx</strong><span>GELU′(x + b) · dout</span></li>
<li class="step-3"><strong>dbias</strong><span>column sum of dx</span></li>
</ol>
<figcaption class="diagram-caption">The fused bias in the MLP: forward in one pass, bias gradient from the column sum.</figcaption>
</figure>

<div class="callout callout-tip" markdown="1">
**Performance note.** At GPT-2 small's MLP size (25.2 million floats), the fused forward moves about 201 MB and the unfused pair about 403 MB. At the T4's datasheet bandwidth (320 GB/s), that is roughly 0.63 ms against 1.26 ms. These are estimates from the datasheet, not measurements; the benchmark reports the real GB/s.
</div>

## How it's tested

The CPU reference in `ref/gelu_ref.hpp` works in **double**, one element at a time. It computes 0.5 · (1 + tanh(u)) and 0.5 · (1 − tanh(u)) separately, each as 1 / (1 + e^(∓2u)), so it needs no subtraction either.

Two CPU-only tests check the reference itself: it must match the plain tanh formulas on [−4, 4], where those are accurate, and its derivative must match a central difference of its forward pass in double.

The GPU tolerance follows from the error analysis. An FP32 evaluation rounds a handful of times, and the error in u is multiplied by |2u| inside the exponential, so the relative error grows with |u|.

The tests allow 2⁻²¹ · (1 + 2|u|) relative for the forward pass and 2⁻¹⁹ · (1 + 2|u|) for the backward, relative to the size of its two terms. |u| is capped at 60, past which the result is exact or below 1e-30.

| Test | **Case** | **Pass condition** |
| --- | --- | --- |
| **ref/** | Reference vs tanh form; derivative vs finite difference | Within 1e-13; within 1e-8 |
| **random/** | n from 1 to 3,000,001, x in [−12, 12] | Within the \|u\| bound |
| **large/** | ±5 to ±FLT_MAX; a bias sum that overflows | x and gradient 1, or ~0; never NaN |
| **bias/** | 7 shapes up to 64 × 3,072; dbias via column sum | Within the \|u\| bound |
| **inplace/, empty/** | out = x, dx = dout, dx = x; n = 0 | Same bound; no error |

In the random, large and bias cases, each output buffer has 5 guard floats after it that must keep their old value, so a kernel that writes past the end fails. The test also checks the exact values GELU(0) = 0 and GELU′(0) = 0.5.

## Run it yourself

The pipeline that ships this series has no GPU: this code was **compiled and reviewed, but not yet run on a GPU**. In a fresh Colab or Kaggle notebook with a T4:

```bash
!git clone https://github.com/leoengufmg/cloud-data-blog.git
%cd cloud-data-blog/projects/minigpt-cuda
!cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
!ctest --test-dir build --output-on-failure
!./build/test_gelu
!./build/bench_gelu
```

`ctest` should report twelve tests as passed. `test_gelu` prints one line per case, such as `random/n=257/fwd PASS max err/tol=…` or `large/positive is x, grad 1 PASS`, and ends with `ALL PASS`.

`bench_gelu` prints four `check/` lines, then one row each for `gelu fwd`, `gelu+bias fwd`, `gelu bwd` and `gelu+bias bwd`. Read **GB/s** and compare it with the peak on the first line. If the fused forward is close to the plain one, the bias costs almost nothing; a large gap would point at the 64-bit modulo.

The code is on GitHub: [`src/kernels/gelu.cu`](https://github.com/leoengufmg/cloud-data-blog/blob/main/projects/minigpt-cuda/src/kernels/gelu.cu), [`tests/test_gelu.cu`](https://github.com/leoengufmg/cloud-data-blog/blob/main/projects/minigpt-cuda/tests/test_gelu.cu) and [`bench/bench_gelu.cu`](https://github.com/leoengufmg/cloud-data-blog/blob/main/projects/minigpt-cuda/bench/bench_gelu.cu).

## Key takeaways

- **GELU** is a smooth ReLU with a small gradient for negative inputs.
- GPT-2 uses the **tanh approximation**, within about 5e-4 of exact GELU.
- **1 + tanh(u) = 2 / (1 + e^(−2u))** avoids the cancellation for negative x.
- The gradient is **s + 2 · x · u′ · s · (1 − s)**, with 1 − s computed as e · s.
- Guard the **inf · 0** case so huge inputs give 1 or 0, not NaN.
- **Fusing the bias** halves the memory traffic of the forward pass.

## Next

Day 13 adds LayerNorm's forward pass, with one warp per row and warp-shuffle reductions for the mean and variance.
