---
layout: post
title: "LayerNorm forward with warp reductions"
description: "minigpt.cu normalizes its activations: a LayerNorm kernel with one warp per row, mean and variance summed with warp shuffles, and the statistics saved for the backward pass."
date: 2027-01-02 07:00:00 -0300
lang: en
categories: [en]
series: minigpt-cuda
series_day: 13
domains: [Core kernels]
tags: [cuda, gpu, llm, open-source]
---

Every transformer block in GPT-2 starts its attention and its MLP with a LayerNorm, and one more sits before the output layer. Today minigpt.cu gets its **LayerNorm forward pass**: a kernel that gives each row of activations zero mean and unit variance, then scales and shifts it with learned parameters.

Below: what LayerNorm computes and why the variance needs care in FP32, how to map one warp to one row, how warp shuffles add up 32 partial sums without shared memory, and what the forward pass must save so the backward pass (Day 14) can reuse it.

<!--more-->

## What LayerNorm computes

A GPT keeps a residual stream of shape (B, T, C): for each of the B · T tokens, a vector of C features (768 in GPT-2 small). LayerNorm treats each token's vector as one row and normalizes it on its own, with no dependence on the other tokens in the batch:

mean = (1/C) · Σ x

var = (1/C) · Σ (x − mean)²

rstd = 1 / √(var + ε)

out = (x − mean) · rstd · weight + bias

The variance divides by C, not C − 1, and ε = 1e-5 sits inside the square root, as in GPT-2. weight and bias are learned vectors of length C, so the network can undo the normalization where it helps. The header spells out the contract:

`src/kernels/layernorm.cuh`

```cpp
//   mean[r] = (1 / C) * sum_c x[r, c]
//   var[r]  = (1 / C) * sum_c (x[r, c] - mean[r])^2
//   rstd[r] = 1 / sqrt(var[r] + eps)
//   out[r, c] = (x[r, c] - mean[r]) * rstd[r] * weight[c] + bias[c]
```

The variance can be computed two ways. The textbook shortcut var = E[x²] − E[x]² needs only one pass over the row, but it subtracts two large, nearly equal numbers. The safe way computes the mean first, then sums (x − mean)² in a second pass.

A quick FP32 experiment on the CPU, with plain sequential sums, shows the difference. Take one row of 768 values 1000 + U(−1, 1), whose true variance is 0.3261:

| Method | **Computed variance** | **Relative error** |
| --- | --- | --- |
| **E[x²] − E[x]², FP32** | −0.375 | 215% |
| **Σ (x − mean)² / C, FP32** | 0.3261231 | 3e-7 |

E[x²] is about 10⁶, where consecutive floats are 0.0625 apart, while the answer is 0.33. The rounding errors in the sum of squares are as large as the answer itself, and here the result even comes out negative. Its square root would be NaN.

<div class="callout callout-trap" markdown="1">
**Common trap.** The one-pass formula passes tests on inputs centered at 0 and fails on real activations, which often carry a large shared offset. Use the two-pass variance; the second read of a row is cheap.
</div>

## One warp per row

For the kernel, each row is an independent reduction of C values. A reduction over C = 768 values is too small to spread across a whole block, and too large for one thread to do alone when there are only 8,192 rows.

A warp, 32 threads that execute together, is a good fit. Lane l of the warp handles columns l, l + 32, l + 64 and so on, so at each step the 32 lanes read 32 consecutive floats: one coalesced 128-byte access. For C = 768 each lane handles 24 columns; for C = 33, lane 0 takes two and the others one each.

<figure class="diagram" markdown="0">
<ol class="flow">
<li class="step-1"><strong>Pass 1</strong><span>each lane sums its columns, the warp adds 32 sums: mean</span></li>
<li class="step-2"><strong>Pass 2</strong><span>sum of (x − mean)², warp sum: rstd</span></li>
<li class="step-3"><strong>Pass 3</strong><span>write (x − mean) · rstd · w + b</span></li>
<li class="step-3"><strong>Lane 0</strong><span>saves mean and rstd for the row</span></li>
</ol>
<figcaption class="diagram-caption">One warp normalizes one row in three passes over it.</figcaption>
</figure>

A block of 256 threads holds 8 warps, so 8 rows per block. The grid is sized from the SM count, as on Day 7, and warps walk the rows with a grid-stride loop:

`src/kernels/layernorm.cu`

```cpp
  const int lane = threadIdx.x % kWarpSize;
  const int64_t warps = (int64_t)gridDim.x * kWarpsPerBlock;
  // row is the same for all lanes of a warp, so a warp enters and leaves the loop as a whole
  // and the shuffles always see 32 active lanes.
  for (int64_t row = (int64_t)blockIdx.x * kWarpsPerBlock + threadIdx.x / kWarpSize; row < N;
       row += warps) {
```

The bounds check is on the row, not the column. The comment carries the key constraint: `row` depends only on the warp, so all 32 lanes either process a row or leave together. That matters in the next section.

<div class="callout callout-key" markdown="1">
**Key idea.** Pick the unit of parallel work to match the reduction size. Rows of a few hundred to a few thousand values fit one warp; a row of a million values would need a whole block or several.
</div>

## Mean and variance with shuffles

After its loop, each lane holds a partial sum. The warp must add 32 of them. The classic way writes them to shared memory and adds them in a tree with `__syncthreads()` between levels. Warp shuffles skip shared memory: `__shfl_xor_sync(mask, v, offset)` returns the value of `v` held by lane `lane ^ offset`, register to register.

`src/kernels/layernorm.cu`

```cpp
__device__ __forceinline__ float warp_sum(float v) {
  for (int offset = kWarpSize / 2; offset > 0; offset /= 2) {
    v += __shfl_xor_sync(0xffffffffu, v, offset);
  }
  return v;
}
```

With offsets 16, 8, 4, 2 and 1, this is a butterfly. After the first step, lane 0 holds lanes 0 + 16, lane 1 holds 1 + 17, and so on. After five steps every lane holds the full sum, not just lane 0, so every lane can use the mean right away without a broadcast.

Two properties of this loop are easy to miss:

| Property | **Why it holds** | **What breaks it** |
| --- | --- | --- |
| **All lanes get the same sum** | Lane i adds v[i] + v[i ^ o] and lane i ^ o adds v[i ^ o] + v[i]; FP addition is commutative | `__shfl_down_sync`: only lane 0 ends with the total |
| **Full mask is valid** | The row loop keeps whole warps active | An `if (col < C) warp_sum(...)` per lane |

The mask `0xffffffff` promises that all 32 lanes call the shuffle together. A lane that skipped the call would leave the result undefined. That is why the loop over columns ends before the shuffle: lanes with fewer columns add fewer terms, but they all reach `warp_sum`.

The two reductions then give the statistics:

`src/kernels/layernorm.cu`

```cpp
    // Pass 1: mean. Each lane sums its columns, then the warp adds the 32 partial sums.
    float sum = 0.f;
    for (int c = lane; c < C; c += kWarpSize) sum += xr[c];
    const float m = warp_sum(sum) / C;

    // Pass 2: variance around the mean (no E[x^2] - E[x]^2 cancellation).
    float sq = 0.f;
    for (int c = lane; c < C; c += kWarpSize) {
      const float d = xr[c] - m;
      sq += d * d;
    }
    const float s = 1.f / sqrtf(warp_sum(sq) / C + eps);
```

Each value passes through at most ⌈C/32⌉ additions in its lane plus 5 in the butterfly: 29 for C = 768, instead of 767 for one long sequential sum. Shorter chains of additions also mean less rounding error, which the tests use in their tolerance.

<div class="callout callout-tip" markdown="1">
**Performance note.** The kernel reads each row three times. A row of 768 floats is 3 KB, so the second and third reads should mostly come from cache, and DRAM traffic should stay close to one read of x plus one write of out. The benchmark reports GB/s against that compulsory traffic; measure it on your GPU.
</div>

## Saving statistics for backward

The backward pass needs (x − mean) · rstd for every element of a row. It could recompute the mean and variance, but that means two more reductions. Instead, the forward pass stores two floats per row:

`src/kernels/layernorm.cu`

```cpp
    if (lane == 0) {  // saved for the backward pass
      if (mean) mean[row] = m;
      if (rstd) rstd[row] = s;
    }
```

Since every lane holds the same `m` and `s`, any lane could write them; lane 0 does. Storing **rstd** rather than the variance saves the backward pass a square root and a division per row.

Either pointer may be null, which skips the store. During text generation no backward pass follows, so there is nothing to save. The cost of saving is small compared with the activations themselves:

| Tensor (GPT-2 small, 8 × 1,024 tokens) | **Size per LayerNorm** |
| --- | --- |
| **Input x (also kept for backward)** | 8,192 × 768 floats = 25.2 MB |
| **mean and rstd** | 2 × 8,192 floats = 64 KB |

Each lane writes only the columns it read, so the output may overwrite the input (`out == x`). In training, though, the input is needed again by the backward pass, so minigpt.cu will keep it.

## How it's tested

The CPU reference in `ref/layernorm_ref.hpp` follows the definition in **double**: one sequential loop for the mean, one for the variance around it, one for the output. It shares nothing with the kernel's lane layout or shuffles.

The tolerance comes from an error analysis in the test's header. With k = ⌈C/32⌉ + 5 additions per sum and r = max |x| · rstd, the row's largest value in units of its standard deviation, the test allows g · A for the mean, where g = 2⁻²¹ · (k + 6) and A = max |x|. The output bound grows with r, because FP32 cannot store x more precisely than about 6e-8 · |x| to begin with.

| Test | **Case** | **Pass condition** |
| --- | --- | --- |
| **shape/** | C = 1 to 3,072, incl. 31, 33, 767, 769; N = 1, 7, 9, 70 | out, mean, rstd within the bound; guards intact |
| **grid-stride/, gpt2/** | N = 100,000 × C = 33; N = 8,192 × C = 768 | Within the bound |
| **offset/, scale/** | Offsets −300 to 1,000; scales 1e-15 to 1e15 | Within the bound |
| **constant-rows, hand-worked** | Variance 0; a 2 × 4 case with exact values | out ≈ bias; bit-exact |
| **in-place, null-stats, deterministic, empty** | out = x; null mean/rstd; two runs; N = 0 | Within the bound; identical; no error |

Every output buffer has 5 guard floats after it that must keep their old value, so a kernel that writes past the end of out, mean or rstd fails.

## Run it yourself

The pipeline that ships this series has no GPU: this code was **compiled and reviewed, but not yet run on a GPU**. In a fresh Colab or Kaggle notebook with a T4:

```bash
!git clone https://github.com/leoengufmg/cloud-data-blog.git
%cd cloud-data-blog/projects/minigpt-cuda
!cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
!ctest --test-dir build --output-on-failure
!./build/test_layernorm
!./build/bench_layernorm
```

`ctest` should report thirteen tests as passed. `test_layernorm` prints one line per check, such as `shape/N=9,C=33/out PASS max err/tol=…` or `hand-worked/bit-exact PASS`, and ends with `ALL PASS`.

`bench_layernorm` prints three `check/` lines, then one row each for C = 768, 1,024 and 1,600. Read **GB/s** and compare it with the peak on the first line. A value well below the peak would suggest the second and third reads of each row are going to DRAM instead of cache.

The code is on GitHub: [`src/kernels/layernorm.cu`](https://github.com/leoengufmg/cloud-data-blog/blob/main/projects/minigpt-cuda/src/kernels/layernorm.cu), [`tests/test_layernorm.cu`](https://github.com/leoengufmg/cloud-data-blog/blob/main/projects/minigpt-cuda/tests/test_layernorm.cu) and [`bench/bench_layernorm.cu`](https://github.com/leoengufmg/cloud-data-blog/blob/main/projects/minigpt-cuda/bench/bench_layernorm.cu).

## Key takeaways

- **LayerNorm** normalizes each token's vector on its own, then scales and shifts it.
- Compute the variance in **two passes**; E[x²] − E[x]² can even go negative in FP32.
- **One warp per row** gives coalesced reads and needs no shared memory.
- A **butterfly of `__shfl_xor_sync`** leaves the full sum in every lane.
- Keep whole warps active so the **full shuffle mask** is valid.
- Save **mean and rstd** per row: 64 KB that spares the backward pass two reductions.

## Next

Day 14 derives LayerNorm's backward pass: dx with two reductions per row, and the weight and bias gradients accumulated across rows, checked with finite differences.
