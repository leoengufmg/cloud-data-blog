---
layout: post
title: "Matrix multiply backward: gradients for a linear layer"
description: "minigpt.cu learns to train: the matmul backward pass computes dA, dB and the bias gradient by reusing the forward kernels on transposed copies, checked with finite differences."
date: 2026-12-30 07:00:00 -0300
lang: en
categories: [en]
series: minigpt-cuda
series_day: 11
domains: [Core kernels]
tags: [cuda, gpu, llm, open-source]
---

Three days of matrix multiply gave minigpt.cu a fast forward pass. A model that only runs forward cannot learn, so today the series turns to training: the **backward pass of the matmul**, which turns the gradient of the loss with respect to a layer's output into gradients for its input, its weights and its bias. Every linear layer of the GPT will call it.

Below: where the formulas dA = dC · Bᵀ and dB = Aᵀ · dC come from, how the backward pass reuses yesterday's forward kernels by transposing first, why the bias gradient is a column sum, and how a finite-difference test checks all of it against the forward pass itself.

<!--more-->

## Gradients dA and dB

In the code the forward pass is out = a · b + bias, with a (M, K) holding M tokens of K input features, b (K, N) the weights and out (M, N) the result. Backpropagation hands the layer dout = ∂L/∂out, one number per output, and asks for the gradient of the loss L with respect to everything the layer read.

Take one input, a[m, k]. It appears in row m of out only, multiplied by b[k, n] in out[m, n]. The chain rule adds up its effect on each of those outputs:

∂L/∂a[m, k] = Σₙ dout[m, n] · b[k, n]

That sum runs over n, along row m of dout and row k of b. Read as a matrix product, it is dout times b **transposed**. The same argument for b[k, n], which meets a[m, k] once in every row m, gives a sum over m: a transposed times dout. The header states all three:

`src/kernels/matmul.cuh`

```cpp
// Given dout = dL/dout (M, N), the gradients of a scalar loss L are
//   da    (M, K) = dout · bᵀ             da[m, k]  = sum over n of dout[m, n] * b[k, n]
//   db    (K, N) = aᵀ · dout             db[k, n]  = sum over m of a[m, k] * dout[m, n]
//   dbias (N)    = column sum of dout    dbias[n]  = sum over m of dout[m, n]
```

A quick way to remember the formulas is that the shapes allow only one arrangement. A gradient has the shape of what it differentiates, and each product must use dout (M, N) once:

| Gradient | **Shape** | **Product** | **Sum runs over** |
| --- | --- | --- | --- |
| **da** | (M, K) | (M, N) · (N, K) | N output features |
| **db** | (K, N) | (K, M) · (M, N) | M tokens |
| **dbias** | (N) | sum of M rows | M tokens |

Each of the two products costs 2 · M · K · N FLOPs, as much as the forward pass. That is where the rule of thumb "a training step costs about three forward passes" comes from: one forward, two backward.

<div class="callout callout-key" markdown="1">
**Key idea.** The sum in db runs over **tokens**. Every token in the batch adds its contribution to the same weight gradient, so one backward pass turns the whole batch into a single update direction for each weight.
</div>

## Reusing the forward kernel with transposes

`matmul_forward` computes a · b for row-major a and b, but both backward products have a transposed operand. One option is new kernels that read their operand transposed. The other is to **transpose into a scratch buffer and call the kernels we already have**.

minigpt.cu takes the second route today. It reuses three days of tested code, and every forward kernel (naive, tiled, register-tiled) becomes a backward kernel for free:

`src/kernels/matmul.cu`

```cpp
  if (want_da) {
    matmul_transpose(scratch, b, K, N);                            // scratch = bᵀ (N, K)
    matmul_forward(da, dout, scratch, nullptr, M, N, K, kernel);  // (M, N) · (N, K)
  }
  if (want_db) {
    matmul_transpose(scratch, a, M, K);                            // scratch = aᵀ (K, M)
    matmul_forward(db, scratch, dout, nullptr, K, M, N, kernel);  // (K, M) · (M, N)
  }
  if (dbias) matmul_bias_backward(dbias, dout, M, N);
```

One scratch buffer serves both transposes. Everything runs in order on the default stream, so the transpose of a cannot start before the da product has finished reading bᵀ. The caller allocates the buffer once, sized by `matmul_backward_scratch_floats`, instead of the backward pass allocating memory on every call.

The transpose is not just a loop. A naive one reads rows of the input and writes columns of the output, so one of the two sides is never coalesced.

`matmul_transpose` stages a 32 × 32 tile in shared memory. A warp reads 32 consecutive floats of a row, and after a `__syncthreads` it writes 32 consecutive floats of an output row by reading a **column** of the tile. A column read is a classic bank conflict, fixed with one padding float per row:

| Tile row length | **Bank of tile[tx][i]** | **Distinct banks** | **Result** |
| --- | --- | --- | --- |
| **32** | i | 1 | 32-way conflict |
| **33 (used)** | (tx + i) % 32 | 32 | Conflict-free |

<div class="callout callout-tip" markdown="1">
**Performance note.** The copies cost extra memory traffic, mostly the transpose of a, which is an activation (M × K). At GPT-2 small's largest shape, mlp proj (8,192 × 3,072), that is about 100 MB read and 100 MB written. At the T4's datasheet bandwidth (320 GB/s) that is roughly 0.6 ms, against about 4.8 ms or more for the 38.7 GFLOP product at its 8.1 TFLOPS FP32 peak. Both are estimates from datasheet numbers, not measurements; the benchmark times each part.
</div>

## Bias gradient as a reduction

The bias is added to every row: out[m, n] includes bias[n] for every token m. So the gradient of bias[n] collects dout[m, n] from every row, a sum down **column n**. That is a reduction, not a matrix product, and it gets its own small kernel:

`src/kernels/matmul.cu`

```cpp
  __shared__ float partial[kBiasY][kBiasX];
  const int tx = threadIdx.x, ty = threadIdx.y;
  const int64_t n = (int64_t)blockIdx.x * kBiasX + tx;
  float acc = 0.f;
  if (n < N)
    for (int64_t m = ty; m < M; m += kBiasY) acc += dout[m * N + n];
  partial[ty][tx] = acc;
  __syncthreads();  // outside the n < N branch: every thread of the block reaches it
  if (ty == 0 && n < N) {
    float sum = 0.f;
    for (int i = 0; i < kBiasY; ++i) sum += partial[i][tx];
    dbias[n] = sum;
  }
```

A block of 32 × 8 threads owns 32 columns. Each of its 8 rows of threads walks every 8th row of dout, and a warp, which is one value of ty, reads 32 consecutive floats: coalesced. The 8 partial sums of each column meet in shared memory and one thread adds them.

There are no atomics, unlike the Day 6 embedding gradient. The order of additions is fixed by M and N, so the same inputs always give the same bits, which keeps training runs reproducible.

<figure class="diagram" markdown="0">
<ol class="flow">
<li class="step-1"><strong>Transpose b</strong><span>scratch = bᵀ</span></li>
<li class="step-2"><strong>da = dout · bᵀ</strong><span>any forward kernel</span></li>
<li class="step-1"><strong>Transpose a</strong><span>same scratch = aᵀ</span></li>
<li class="step-2"><strong>db = aᵀ · dout</strong><span>any forward kernel</span></li>
<li class="step-3"><strong>dbias</strong><span>column sum of dout</span></li>
</ol>
<figcaption class="diagram-caption">matmul_backward: five launches, in order, on one stream.</figcaption>
</figure>

Each gradient is optional: pass a null pointer to skip it. A layer whose input needs no gradient skips da, and a layer without bias skips dbias. All three are overwritten, not accumulated into; adding several gradient contributions together is left to the caller.

## Checking with finite differences

The tests compare each gradient with a CPU reference, but a reference written from the same formulas would share any mistake in them. So one test uses **no formula at all**: it nudges each parameter and watches the loss.

The loss is L = Σ w[m, n] · out[m, n] with fixed random weights w, so dout = w exactly. For each of the 37 parameters of a 3 × 4 × 5 problem (12 in a, 20 in b, 5 in the bias), the test runs the GPU forward pass twice and forms a central difference:

`tests/test_matmul_backward.cu`

```cpp
  auto probe = [&](std::vector<float>& param, const std::vector<float>& grad) {
    for (size_t i = 0; i < param.size(); ++i) {
      const float x = param[i], xp = x + h, xm = x - h;
      param[i] = xp;
      const double Lp = loss();
      param[i] = xm;
      const double Lm = loss();
      param[i] = x;
      const double fd = (Lp - Lm) / ((double)xp - xm);
      const double err = std::fabs(fd - grad[i]);
      if (std::isnan(err)) nan_seen = true;
      else if (err > max_err) max_err = err;
    }
  };
```

The step is unusually large, h = 0.5. That is safe here because L is **linear in any single entry**: the central difference has no truncation error at any h, and only rounding is left. A large step makes the difference L(x + h) − L(x − h) large compared with the FP32 rounding in each loss, and dividing by the actual float difference (x + h) − (x − h) removes the rounding of the inputs.

| Error source | **Bound** |
| --- | --- |
| **One forward output** | < 1.7e-6 (γ(5) × 5.5) |
| **One loss, 15 outputs** | < 2.5e-5 |
| **Difference quotient** | < 5e-5 |
| **Tolerance used** | 1e-4 |

<div class="callout callout-trap" markdown="1">
**Common trap.** For a nonlinear function, such as tomorrow's GELU, a large h is wrong: the truncation error of a central difference grows like h². Too small an h has the opposite problem, because FP32 rounding in L is divided by 2h. Nonlinear checks need a step that balances the two, or a computation in double.
</div>

## How it's tested

The CPU reference `matmul_backward_ref` in `ref/matmul_ref.hpp` loops over the three definitions directly, with no transposes, sums in **double** and rounds once.

The reference also returns each sum of |terms|, s. Any order of FP32 multiply-adds over L terms lands within γ(L) · s of the exact value, and the reference's own rounding adds at most u · s, so every random case allows γ(L + 1) · s, with u = 2⁻²⁴ and γ(j) = j·u / (1 − j·u). L is N for da and M for db and dbias. Each random case runs with all three forward kernels.

| Test | **Case** | **Pass condition** |
| --- | --- | --- |
| **random/** | 9 shapes (37x53x29, 2000x5x70, 70x1000x8, 129x65x257 …) × 3 kernels | Within γ(L + 1) · s |
| **exact/, known/** | Integers in [−2, 2], 3 cases; a 2x3x2 case by hand | Bit-exact |
| **transpose/** | 1x1, 32x32, 33x65, 1x1000, 1000x1, 97x31 | Bit-exact copy |
| **skip/, empty/** | One gradient at a time; M, N or K = 0 | Others untouched; zeros or column sum |
| **finite-diff/** | All 37 parameters of 3x4x5, 3 kernels | Within 1e-4 |

Every output, and the scratch buffer, has 7 guard floats after it that must still hold their old value, so a kernel that writes past an edge fails.

## Run it yourself

The pipeline that ships this series has no GPU: this code was **compiled and reviewed, but not yet run on a GPU**. In a fresh Colab or Kaggle notebook with a T4:

```bash
!git clone https://github.com/leoengufmg/cloud-data-blog.git
%cd cloud-data-blog/projects/minigpt-cuda
!cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
!ctest --test-dir build --output-on-failure
!./build/test_matmul_backward
!./build/bench_matmul_backward
```

`ctest` should report eleven tests as passed. `test_matmul_backward` prints one line per case, such as `random/reg/129x65x257 PASS max err/tol=…` or `finite-diff/tiled/3x4x5 PASS max |fd - grad|=…`, and ends with `ALL PASS`.

For each GPT-2 small layer shape, `bench_matmul_backward` prints a `check/` line, then a `fwd` row, a `bwd` row and one row per part: `T(b)`, `da`, `T(a)`, `db` and `dbias`. Read **GFLOP/s** for the matmul rows and **GB/s** for the transposes and the column sum, then the closing `bwd / fwd` ratios. Expect a bit over 2; much more means the transposes cost more than they should.

The code is on GitHub: [`src/kernels/matmul.cu`](https://github.com/leoengufmg/cloud-data-blog/blob/main/projects/minigpt-cuda/src/kernels/matmul.cu), [`tests/test_matmul_backward.cu`](https://github.com/leoengufmg/cloud-data-blog/blob/main/projects/minigpt-cuda/tests/test_matmul_backward.cu) and [`bench/bench_matmul_backward.cu`](https://github.com/leoengufmg/cloud-data-blog/blob/main/projects/minigpt-cuda/bench/bench_matmul_backward.cu).

## Key takeaways

- **dA = dC · Bᵀ** and **dB = Aᵀ · dC**: the shapes allow only these products.
- The backward pass costs about **two forward matmuls**.
- **Transposing into scratch** reuses every forward kernel for backward.
- A **33-float tile row** makes the shared-memory transpose conflict-free.
- **dbias** is a deterministic column sum, with no atomics.
- **Finite differences** check gradients against the forward pass itself.

## Next

Day 12 adds the GELU activation, forward and backward, using the tanh approximation, with tests on large positive and negative inputs.
