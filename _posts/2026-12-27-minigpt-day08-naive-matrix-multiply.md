---
layout: post
title: "Matrix multiply, the naive way"
description: "minigpt.cu adds its first matrix multiply: one thread per output, a CPU reference with a rigorous error bound, and a benchmark that counts GFLOP/s at GPT-2 small shapes."
date: 2026-12-27 07:00:00 -0300
lang: en
categories: [en]
series: minigpt-cuda
series_day: 8
domains: [Core kernels]
tags: [cuda, gpu, llm, open-source]
---

Almost all the arithmetic in a GPT happens in one operation: multiplying a matrix of activations by a matrix of weights. Today minigpt.cu ships its first matrix multiply, `out = a · b + bias`, in the simplest form that works on a GPU: one thread computes one output element. It is correct for any shape, and it is deliberately slow, which makes it the baseline that the next days will improve.

Below: where matmuls sit in a GPT-2 block, how threads map to outputs, how to count FLOPs, and why the naive kernel wastes most of what the GPU can do.

<!--more-->

## The matmul at the heart of every layer

A GPT-2 block has four linear layers. Each one takes the activations of M tokens, a matrix of shape (M, K), and multiplies it by a weight matrix of shape (K, N), then adds a bias of N values. With a batch of B sequences of T tokens, M = B · T: every token is one row, and the same weights apply to all of them.

| Layer | **Shape (K → N)** | **FLOPs at M = 8,192** |
| --- | --- | --- |
| **qkv** | 768 → 2,304 | 29.0 G |
| **attn proj** | 768 → 768 | 9.7 G |
| **mlp fc** | 768 → 3,072 | 38.7 G |
| **mlp proj** | 3,072 → 768 | 38.7 G |

That is about 116 GFLOP per block for one forward pass of 8 sequences of 1,024 tokens, and GPT-2 small stacks 12 blocks: about 1.4 TFLOP, before the final projection onto the 50,257-token vocabulary adds roughly 632 GFLOP more.

LayerNorm and the element-wise kernels from Day 7 are small next to this, and attention itself is built from two more matmuls. Whatever makes matmul fast makes training fast.

The library call takes row-major matrices, so element (m, k) of a lives at `a[m * K + k]`:

`src/kernels/matmul.cuh`

```cpp
// out[m, n] = sum over k of a[m, k] * b[k, n], plus bias[n] when bias is not null.
// Naive kernel: one thread per output element, each reading a full row of a and column of b
// from global memory and accumulating in FP32. Sizes may be any value >= 0:
//   M == 0 or N == 0  nothing to compute, returns without a launch (pointers may be null)
//   K == 0            out is bias broadcast to every row, or zeros without bias
// a and b may be null only when K == 0. out must not overlap a, b or bias.
// M is limited to 8 * 65,535 = 524,280 rows by the grid's y dimension.
void matmul_forward(float* out, const float* a, const float* b, const float* bias, int M, int K,
                    int N);
```

<div class="callout callout-key" markdown="1">
**Key idea.** A linear layer is a matmul with one row per token. Its cost, 2 · M · K · N FLOPs, grows with the number of tokens times the size of the weight matrix, which is why matmuls dominate both the forward and the backward pass.
</div>

## One thread per output

Every output element out[m, n] is an independent dot product: row m of a with column n of b. Nothing is shared between outputs, so the most direct GPU mapping gives each its own thread:

`src/kernels/matmul.cu`

```cpp
__global__ void matmul_naive_kernel(float* out, const float* a, const float* b,
                                    const float* bias, int M, int K, int N) {
  const int64_t n = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;  // column of out
  const int64_t m = (int64_t)blockIdx.y * blockDim.y + threadIdx.y;  // row of out
  if (m >= M || n >= N) return;  // edge blocks when M or N is not a multiple of the block
  const float* a_row = a + m * K;  // a[m, 0]
  float acc = 0.f;
  for (int k = 0; k < K; ++k) acc += a_row[k] * b[(int64_t)k * N + n];  // 2 FLOPs per k
  if (bias) acc += bias[n];
  out[m * N + n] = acc;
}
```

The grid is two-dimensional. Blocks are 32 × 8 threads, and the choice of which index goes with `threadIdx.x` matters. Here x walks the **columns**, so the 32 threads of a warp share one row m and take 32 consecutive columns:

- **Reads of b are coalesced.** For a given k, the warp reads `b[k * N + n]` for 32 consecutive n: one contiguous 128-byte segment.
- **Reads of a are a broadcast.** All 32 threads read the same `a_row[k]`, one address served to the whole warp.
- **Writes of out are coalesced**, 32 consecutive floats per warp.

Swapping the roles (x walks the rows) would turn the b read into the broadcast, but every read of a and every write of out would then touch 32 different rows: the uncoalesced pattern the Day 5 benchmark's strided kernel measures for embeddings.

A worked example with the test shape M = 37, K = 53, N = 29:

<figure class="diagram" markdown="0">
<ol class="flow">
<li class="step-1"><strong>grid.x = ⌈29 / 32⌉ = 1</strong><span>one block covers all 29 columns</span></li>
<li class="step-1"><strong>grid.y = ⌈37 / 8⌉ = 5</strong><span>five blocks of 8 rows; the last has 5 rows</span></li>
<li class="step-2"><strong>1,280 threads launched</strong><span>5 blocks × 256 threads</span></li>
<li class="step-3"><strong>1,073 compute</strong><span>37 × 29 outputs; 207 exit at the bounds check</span></li>
</ol>
<figcaption class="diagram-caption">The grid rounds both dimensions up to whole blocks; the bounds check sends the extra threads home.</figcaption>
</figure>

The accumulator is FP32, and the bias is added once at the end. When K = 0 the loop never runs, so the output becomes the bias (or zero), the correct value of an empty sum.

## Counting FLOPs

Each term of a dot product is one multiply and one add. Hardware usually fuses the pair into a single FMA instruction, but the convention, used by GPU datasheets too, counts an FMA as 2 FLOPs. So one output costs 2K FLOPs and the whole matmul costs **2 · M · K · N**. The benchmark uses exactly that:

`bench/bench_matmul.cu`

```cpp
    auto r = bench_median(
        [&] { matmul_forward(c.out.data(), c.a.data(), c.b.data(), c.bias.data(), M, K, N); });
    print_bench(c.shape.name, r, 0.0, 2.0 * M * K * N);
```

The M · N bias adds are left out; at these shapes they are under 0.07% of the total. Dividing FLOPs by the median time gives GFLOP/s, and comparing that with the GPU's FP32 peak gives the fraction of the hardware the kernel uses. For a T4, NVIDIA's datasheet lists about 8.1 TFLOPS FP32.

It also helps to count bytes. The **compulsory** traffic is reading a and b once and writing out once. For the qkv shape that is about 108 MB for 29 GFLOP:

| Quantity | **qkv shape** | **Meaning** |
| --- | --- | --- |
| **FLOPs** | 29.0 G | 2 · M · K · N |
| **Compulsory bytes** | 108 MB | a, b, bias, out once each |
| **Intensity** | ~269 FLOP/byte | FLOPs per compulsory byte |
| **T4 balance point** | ~25 FLOP/byte | 8.1 TFLOPS / 320 GB/s |

An intensity ten times above the balance point means matmul is **compute-bound by nature**: done well, the arithmetic units, not memory, set the speed. That is the opposite of Day 7's element-wise kernels.

## Why it is slow

The naive kernel does not get anywhere near that. Look at what one warp does per step of the k loop: 32 FMAs (64 FLOPs) and loads of 128 bytes of b plus 4 bytes of a. That is about **0.5 FLOP per byte requested**, fifty times below the balance point. The kernel turns a compute-bound problem into a memory-bound one.

The reason is reuse that never happens. Every element of a is needed by N outputs, and every element of b by M outputs. Each thread fetches its own copies:

<figure class="diagram" markdown="0">
<ol class="flow">
<li class="step-1"><strong>One output</strong><span>reads K floats of a and K floats of b</span></li>
<li class="step-2"><strong>All outputs</strong><span>2 · M · N · K float loads in total</span></li>
<li class="step-2"><strong>Unique data</strong><span>only M · K + K · N floats</span></li>
<li class="step-3"><strong>qkv shape</strong><span>each b value requested by 8,192 threads</span></li>
</ol>
<figcaption class="diagram-caption">The data a matmul needs is small; the naive kernel requests it again for every output that uses it.</figcaption>
</figure>

The L1 and L2 caches absorb part of this: the 8 rows of a block, and blocks running at the same time, read the same b values, so many requests never reach DRAM. But the kernel leaves that reuse to chance. If every request went to DRAM, 0.5 FLOP per byte at a T4's 320 GB/s would cap it near 155 GFLOP/s. The caches can lift it above that bound, but nothing in the code makes the reuse systematic.

Two more costs add up. Every FMA comes with two load instructions, so the load/store units, which have lower throughput than the FP32 units, become a bottleneck alongside them. And each thread keeps a single accumulator, so the FMAs of a thread form one long dependency chain.

<div class="callout callout-tip" markdown="1">
**Performance note.** Expect the naive kernel to reach only a small fraction of the FP32 peak. That is a prediction from the byte counts above, not a measurement: the pipeline has no GPU, and the benchmark is there for you to check. Day 9 attacks the reuse problem directly by loading tiles of a and b into shared memory once per block.
</div>

## How it's tested

The CPU reference in `ref/matmul_ref.hpp` is the textbook triple loop over m, n and k, summed in **double** and rounded once, so it is far more accurate than the FP32 kernel. It knows nothing about blocks or warps.

The tolerance comes from a standard error bound rather than a guess. Summing K products plus a bias in FP32, in any order, with or without FMA, stays within γ(K + 1) · s of the exact result, where u = 2⁻²⁴, γ(j) = j·u / (1 − j·u), and s is the sum of the absolute values of the terms.

The test uses γ(K + 2) · s to also cover the reference's own rounding. The bound grows with the reduction length K, and each random test prints how close the worst element came to it (`max err/tol`).

| Test | **Case** | **Pass condition** |
| --- | --- | --- |
| **random/** | 9 odd shapes (37x53x29, 1x1000x1, 129x65x257 …), ± bias | Every element within γ(K + 2) · s |
| **exact/** | Integers in [−2, 2] | Bit-exact |
| **known/** | 2x3x2 by hand, with bias | Exact values |
| **identity/** | a · I | Bit-exact copy of a |
| **empty-k/, empty/** | K = 0; M or N = 0 | Bias or zeros (K = 0); no launch (M or N = 0) |

The random, exact, identity and empty-k cases also write into a buffer with 7 guard floats past the end of out, which must come back unchanged, so an edge block that writes outside the matrix fails.

## Run it yourself

The pipeline that ships this series has no GPU: this code was **compiled and reviewed, but not yet run on a GPU**. In a fresh Colab or Kaggle notebook with a T4:

```bash
!git clone https://github.com/leoengufmg/cloud-data-blog.git
%cd cloud-data-blog/projects/minigpt-cuda
!cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
!ctest --test-dir build --output-on-failure
!./build/test_matmul
!./build/bench_matmul
```

`ctest` should now report eight tests as passed. `test_matmul` prints one line per case, such as `random/37x53x29+bias PASS max err/tol=…` and `exact/1x4097x3+bias PASS`, and ends with `ALL PASS`.

`bench_matmul` prints the GPU name and SM count, four `check/` lines, then one timing row per shape: `qkv`, `attn proj`, `mlp fc` and `mlp proj`. Read **median_ms** and **GFLOP/s**, and divide GFLOP/s by your GPU's FP32 peak to get the fraction of the hardware in use.

The GB/s column shows `-` on purpose: the naive kernel re-reads data through the caches, so bytes moved have no simple formula. Run it twice before trusting the numbers, and keep them: Day 9 will compare against them.

The code is on GitHub: [`src/kernels/matmul.cu`](https://github.com/leoengufmg/cloud-data-blog/blob/main/projects/minigpt-cuda/src/kernels/matmul.cu), [`ref/matmul_ref.hpp`](https://github.com/leoengufmg/cloud-data-blog/blob/main/projects/minigpt-cuda/ref/matmul_ref.hpp), [`tests/test_matmul.cu`](https://github.com/leoengufmg/cloud-data-blog/blob/main/projects/minigpt-cuda/tests/test_matmul.cu) and [`bench/bench_matmul.cu`](https://github.com/leoengufmg/cloud-data-blog/blob/main/projects/minigpt-cuda/bench/bench_matmul.cu).

## Key takeaways

- Linear layers are matmuls, and they hold **most of a GPT's FLOPs**.
- A matmul costs **2 · M · K · N** FLOPs; an FMA counts as 2.
- **Columns on threadIdx.x**: coalesced b and out, broadcast a.
- Matmul is **compute-bound by nature**: ~269 FLOP/byte for qkv.
- The naive kernel **re-reads instead of reusing**: ~0.5 FLOP/byte.
- Tolerances come from an **error bound** that grows with K, not a guess.

## Next

Day 9 adds a tiled matmul next to this one: each block loads tiles of a and b into shared memory once and reuses them, with tests on shapes that are not multiples of the tile and a benchmark comparing both.
