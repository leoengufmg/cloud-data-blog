---
layout: post
title: "Embedding backward with atomics"
description: "minigpt.cu writes its first backward kernel: gradients for the token and position tables, where repeated tokens collide and atomicAdd keeps every update."
date: 2026-12-25 07:00:00 -0300
lang: en
categories: [en]
series: minigpt-cuda
series_day: 6
domains: [Foundations]
tags: [cuda, gpu, llm, open-source]
---

Yesterday's kernel turned token ids into vectors by adding a row of `wte` and a row of `wpe`. Training needs the reverse direction: given how the loss changes with each output vector, how should each table row change? Today ships the embedding backward pass, the first gradient kernel in minigpt.cu. It looks like the forward pass run backwards, but one detail changes everything: many threads now write to the same place.

Below: why the gradient of a lookup is a scatter-add, why a plain `+=` loses updates and `atomicAdd` does not, what happens when thousands of threads hit the same address, and how to get the same bits on every run when that matters.

<!--more-->

## Scatter-add gradients

The forward pass computed `out[b, t, :] = wte[tok, :] + wpe[t, :]`. Each output row depends on exactly one `wte` row and one `wpe` row, with weight 1. By the chain rule, the gradient of a table row is the sum of the output gradients of every place that row was used:

- `dwte[v, :]` = sum of `dout[b, t, :]` over all (b, t) where `tokens[b, t] == v`
- `dwpe[t, :]` = sum of `dout[b, t, :]` over the batch index b

The forward pass was a **gather** (each output reads one table row). Its backward is a **scatter-add** (each gradient row is added into one table row). The CPU reference in this PR says it in the plainest possible way, one batch row at a time:

`ref/embedding_ref.hpp`

```cpp
  for (int b = 0; b < B; ++b) {
    for (int t = 0; t < T; ++t) {
      int32_t tok = tokens[(size_t)b * T + t];
      const float* g = &dout[((size_t)b * T + t) * C];
      for (int c = 0; c < C; ++c) {
        if (tok >= 0 && tok < V) dwte[(size_t)tok * C + c] += g[c];
        dwpe[(size_t)t * C + c] += g[c];
      }
    }
  }
```

Both gradients are **accumulated** (`+=`), not overwritten. That matches how training uses them: the gradients are zeroed once per optimizer step, and when a step is split into several micro-batches each backward pass adds its share.

| Array | **Shape** | **Written by** |
| --- | --- | --- |
| **dout** | (B, T, C) | the layer above (input here) |
| **dwte** | (V, C) | scatter-add, keyed by token id |
| **dwpe** | (T_max, C) | sum over b, only rows t < T |

The two gradients have very different structures. For `dwpe` we know in advance which outputs feed which row: row t always receives exactly B contributions. For `dwte` it depends on the data: a row may receive zero contributions or thousands.

## Why atomicAdd is needed

The natural GPU mapping keeps yesterday's layout: **thread `idx` owns `dout[idx]`** and adds it to the right `dwte` entry. Consecutive threads take consecutive channels, so a warp reads 32 neighboring floats of `dout` and updates 32 neighboring floats of one `dwte` row.

The problem is two threads in different warps whose rows hold the same token. A plain `dwte[i] += g` is three steps: load, add, store. If both threads load before either stores, the second store overwrites the first and one gradient disappears.

<figure class="diagram" markdown="0">
<ol class="flow">
<li class="step-1"><strong>Both load</strong><span>A and B read dwte[i] = 0.5</span></li>
<li class="step-2"><strong>Both add</strong><span>A has 0.5 + 0.25, B has 0.5 + 1.0</span></li>
<li class="step-2"><strong>A stores</strong><span>dwte[i] = 0.75</span></li>
<li class="step-3"><strong>B stores</strong><span>dwte[i] = 1.5; A's 0.25 is lost</span></li>
</ol>
<figcaption class="diagram-caption">A lost update: the correct result is 1.75, but the last store wins.</figcaption>
</figure>

`atomicAdd` performs the load, add and store as one indivisible operation on that address, so concurrent updates are applied one after another and none is lost. The kernel is the forward kernel with the gather turned into an atomic scatter:

`src/kernels/embedding.cu`

```cpp
  int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n) return;
  int64_t bt = idx / C;    // row of dout: position b * T + t
  int c = (int)(idx % C);  // channel
  int tok = tokens[bt];
  if (tok < 0 || tok >= V) return;  // never index dwte with a bad id
  atomicAdd(&dwte[(int64_t)tok * C + c], dout[idx]);
```

When C is a multiple of 32 (768 for GPT-2 small), a warp's 32 addresses are 32 different channels of one row; more generally, a warp cannot collide with itself as long as C ≥ 32. Collisions then come from **different warps** whose rows hold the same id. An id outside [0, V) adds nothing: the forward pass already turned that row into NaN, and the backward pass must not write outside `dwte`.

`dwpe` needs no atomics at all. Its structure is fixed, so one thread can own each `dwpe[t, c]`, loop over the B batch entries in a register and add the total once. One owner per output means no races, and the sum order is always b = 0, 1, ..., B − 1.

<div class="callout callout-trap" markdown="1">
**Common trap.** "It's only a few collisions, plain `+=` is fine." It is not: a lost update is silent, the loss still goes down, and the model trains slightly wrong. With a character-level vocabulary like Day 4's, a few dozen symbols, almost every id repeats dozens of times or more in each batch.
</div>

## Contention and its cost

Atomics are not free when they collide. Updates to the same address cannot overlap: the memory system applies them one after another. So the cost depends on the **data**, not just the array sizes. With B × T = 8,192 rows per batch:

| Id distribution | **Rows per used id** | **Expected atomic behavior** |
| --- | --- | --- |
| **uniform over 50,257** | mostly 1 | rare collisions, close to a plain write |
| **64 distinct ids** | about 128 | moderate queues on 64 rows |
| **one id** | all 8,192 | 8,192 serialized updates per address |
| **real text** | skewed | frequent tokens dominate |

Real text sits in between: in English, a few tokens (spaces, "the", commas) are far more frequent than the rest, so their rows take most of the collisions.

`bench/bench_embedding_backward.cu` builds the three synthetic cases at GPT-2 small sizes (B = 8, T = 1024, C = 768, V = 50,257) and times the atomic kernel on each. The ids of the 64-id case are spread across the table, so the rows are far apart in memory:

`bench/bench_embedding_backward.cu`

```cpp
    // Ids spread over the whole table: distinct values 0, step, 2 * step, ... below V.
    const int step = V / cs.distinct;
    std::vector<int32_t> tokens(BT);
    for (int i = 0; i < BT; ++i) {
      int k = (int)(u[i] * cs.distinct);
      tokens[i] = (k < cs.distinct ? k : cs.distinct - 1) * step;
    }
```

The bench's GB/s column counts only the bytes of `dout` and the ids. Each atomic also reads and writes back a piece of `dwte`, so even the best case will print a GB/s well below the peak.

<div class="callout callout-tip" markdown="1">
**Performance note.** Expect the uniform case to be the fastest of the three `atomic` rows, and the single-id case to be much slower, because all its updates queue on 768 addresses. That expectation comes from how atomics are serialized, not from a measurement: compare the three `atomic` rows yourself.
</div>

## Deterministic alternatives

Atomics guarantee that **every update is applied**, but not **in which order**. FP32 addition is not associative, so a different order can give different last bits. A worked example with 2^24 = 16,777,216, where FP32 can no longer represent odd integers:

| Order | **Steps** | **FP32 result** |
| --- | --- | --- |
| **(2^24 + 1) + 1** | 2^24 + 1 rounds to 2^24, then again | 16,777,216 |
| **2^24 + (1 + 1)** | 1 + 1 = 2 is exact, 2^24 + 2 is exact | 16,777,218 |

So two runs of the atomic kernel on the same batch can produce `dwte` values that differ in their last bits. That is harmless for training, since the noise is far below the gradient noise of sampling a batch. It does matter when you debug a divergence or need bit-identical reruns.

The fix is to give every output one owner, as `dwpe` already does. For `dwte`, the bench shows one way: group the row indices by id first (a counting sort on the host, not timed), then let thread (v, c) sum the rows of id v in increasing order:

`bench/bench_embedding_backward.cu`

```cpp
  int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= VC) return;
  int v = (int)(idx / C);
  int c = (int)(idx % C);
  int begin = start[v], end = start[v + 1];
  if (begin == end) return;  // id v is not in the batch
  float sum = 0.f;
  for (int k = begin; k < end; ++k) sum += dout[(int64_t)rows[k] * C + c];
  dwte[idx] += sum;
```

The trade-offs move with the data:

| Approach | **Deterministic** | **Weak spot** |
| --- | --- | --- |
| **atomicAdd** (library) | no | many repeats of one id |
| **grouped by id** (bench) | yes | needs a sort; one id leaves C threads busy |
| **owner per (v, c), full scan** | yes | every thread scans all B × T ids |

The grouped kernel launches V × C threads, and most of them exit immediately in the uniform case. In the single-id case only 768 threads have work, each summing 8,192 values one after another, which leaves most of the GPU idle. Neither kernel wins everywhere, which is why the library keeps the simple atomic version and the bench keeps the comparison.

<div class="callout callout-key" markdown="1">
**Key idea.** Atomics fix correctness, not order. When you need the same bits on every run, give each output exactly one owner and fix its summation order.
</div>

## How it's tested

The CPU reference walks the batch in order with plain `+=`: no atomics, no flat-index arithmetic. The key trick is the input data. Random floats summed in a different order differ in the last bits, which would force loose tolerances.

So most tests use values that are **multiples of 1/64**: a sum of such values is exact in FP32 in any order while its magnitude stays below 2^24 / 64 = 262,144. With those inputs the tests demand a bit-exact match, even though the atomic order changes from run to run.

| Test | **Case** | **Pass condition** |
| --- | --- | --- |
| **shape/** | 5 random shapes, B·T·C up to 395,780, none a multiple of 256 | Within 2n²u, n = terms per sum |
| **collide/** | All 268 rows on one id; 303 rows on 3 ids | Bit-exact vs reference |
| **known/** | dout = 1 everywhere | dwte = id counts, dwpe = B |
| **accumulate/, dwpe/** | Two calls on nonzero gradients; dwpe longer than T | Exact; extra rows untouched |
| **ids/, adjoint/** | Ids −1 and V; forward vs backward | Guard rows stay 0; dot products equal |

For the random-float shapes, the tolerance comes from the standard bound for recursive summation: each side of the comparison is within n² × 2^-24 × max|x| of the exact sum, where n counts the terms in one gradient element, so the two may differ by twice that.

The adjoint test checks Day 5 and Day 6 together: since the embedding is linear, ⟨forward(wte, wpe), dout⟩ must equal ⟨wte, dwte⟩ + ⟨wpe, dwpe⟩, and with 1/64 multiples both sides are exact in double.

## Run it yourself

The pipeline that ships this series has no GPU: this code was **compiled and reviewed, but not yet run on a GPU**. In a fresh Colab or Kaggle notebook with a T4:

```bash
!git clone https://github.com/leoengufmg/cloud-data-blog.git
%cd cloud-data-blog/projects/minigpt-cuda
!cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
!ctest --test-dir build --output-on-failure
!./build/test_embedding_backward
!./build/bench_embedding_backward
```

`ctest` should now report six tests as passed. `test_embedding_backward` prints one `PASS` or `FAIL` line per check (for example `shape/3x37x11/dwte` and `shape/3x37x11/dwpe`). The exact comparisons show `max_err=0.000e+00`, `known/counts` and `ids/out of range skipped` print just `PASS`, and `adjoint/fwd vs bwd` prints two equal values, `lhs` and `rhs`.

The random `shape/.../dwte` lines may show a small nonzero `max_err`, which changes between runs because the atomic order does. It ends with `ALL PASS`.

`bench_embedding_backward` prints the GPU name and its peak bandwidth. Then, for each distribution (`uniform`, `64 ids`, `one id`), it prints two `check/` lines (`check/atomic …`, `check/sorted …`) followed by two timing rows (`atomic …`, `sorted …`). It ends with `check/dwpe` and a `dwpe` row.

Read **median_ms** and **GB/s**: compare the three `atomic` rows with each other, then each `atomic` row with the `sorted` row of the same distribution, and the last row, `dwpe`, with the peak. Run it twice before trusting the numbers.

The code is on GitHub: [`src/kernels/embedding.cu`](https://github.com/leoengufmg/cloud-data-blog/blob/main/projects/minigpt-cuda/src/kernels/embedding.cu), [`ref/embedding_ref.hpp`](https://github.com/leoengufmg/cloud-data-blog/blob/main/projects/minigpt-cuda/ref/embedding_ref.hpp), [`tests/test_embedding_backward.cu`](https://github.com/leoengufmg/cloud-data-blog/blob/main/projects/minigpt-cuda/tests/test_embedding_backward.cu) and [`bench/bench_embedding_backward.cu`](https://github.com/leoengufmg/cloud-data-blog/blob/main/projects/minigpt-cuda/bench/bench_embedding_backward.cu).

## Key takeaways

- The backward of a gather is a **scatter-add**.
- Repeated ids make threads collide; plain `+=` **silently loses** updates.
- `atomicAdd` keeps every update; **contention** sets its cost.
- Atomics fix correctness, **not order**: last bits can change between runs.
- **One owner per output** gives the same bits every run.

## Next

Day 7 writes the element-wise kernels a transformer uses everywhere (add, scale, residual add) and compares scalar loads with `float4` vectorized loads.
