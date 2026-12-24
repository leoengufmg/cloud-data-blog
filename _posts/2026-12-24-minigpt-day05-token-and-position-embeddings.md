---
layout: post
title: "Token and position embeddings: the forward pass"
description: "minigpt.cu writes its first model kernel: an embedding lookup that turns a (B, T) batch of token ids into (B, T, C) vectors by adding a token row and a position row."
date: 2026-12-24 07:00:00 -0300
lang: en
categories: [en]
series: minigpt-cuda
series_day: 5
domains: [Foundations]
tags: [cuda, gpu, llm, open-source]
---

Yesterday minigpt.cu learned to turn text into batches of integer ids. A transformer cannot do arithmetic on ids, though: it needs a vector of numbers for every token. Today ships the first kernel of the model itself, the embedding forward pass, which looks up one learned vector for each token, adds one learned vector for its position, and writes a (B, T, C) array for the first transformer block to read.

Below: what an embedding lookup really computes, how the kernel assigns one thread to each output number, why the position vector is added rather than appended, and why the order in which threads walk the output decides how fast the kernel can be.

<!--more-->

## What an embedding lookup is

An **embedding table** is a matrix with one row per vocabulary entry. In GPT-2 it is called `wte` ("word token embeddings") and has shape (V, C): V = 50,257 tokens, C = 768 channels in the small model. Looking up token `v` means reading row `v`. Mathematically that is the same as multiplying a one-hot vector of length V by the matrix, but nobody does the multiply: it would cost V × C operations to produce C numbers that a single row read gives directly.

The rows start random (Day 2's initializers) and are trained like any other weight. Tokens that behave alike in the training text end up with rows that point in similar directions, which is what makes the vectors useful to the layers above.

For one batch the shapes are:

| Array | **Shape** | **Contents** |
| --- | --- | --- |
| **tokens** | (B, T) | int32 ids from Day 4's `DeviceBatch` |
| **wte** | (V, C) | one row per vocabulary entry |
| **wpe** | (T_max, C) | one row per position |
| **out** | (B, T, C) | one vector per token in the batch |

The interface states that contract in its header, including what happens to an id that does not belong to the vocabulary:

`src/kernels/embedding.cuh`

```cpp
// out[b, t, :] = wte[tokens[b, t], :] + wpe[t, :]
// One thread per output element. An id outside [0, V) is never used as an index: its whole
// output row is set to NaN, so a bad batch shows up in the loss instead of reading
// out of bounds. out must not overlap the inputs.
void embedding_forward(float* out, const int32_t* tokens, const float* wte, const float* wpe,
                       int B, int T, int C, int V);
```

<div class="callout callout-trap" markdown="1">
**Common trap.** Trusting every id. A tokenizer built for another dataset, or a vocabulary size passed wrong, gives ids at or past V, and `wte[tok * C + c]` then reads memory that belongs to something else, silently. The kernel checks the range and writes NaN, which shows up in the loss on the first step.
</div>

## One thread per output element

The output has B × T × C numbers, and each one depends only on one entry of `wte`, one entry of `wpe` and one id. There is nothing to share and nothing to reduce, so the simplest mapping works: **thread `idx` computes `out[idx]`**. The kernel recovers the batch row, channel and position from the flat index:

`src/kernels/embedding.cu`

```cpp
  int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n) return;
  int64_t bt = idx / C;    // row of out: position b * T + t
  int c = (int)(idx % C);  // channel
  int t = (int)(bt % T);   // position in the sequence
  int tok = tokens[bt];
  if (tok < 0 || tok >= V) {  // never index wte with a bad id
    out[idx] = NAN;
    return;
  }
  out[idx] = wte[(int64_t)tok * C + c] + wpe[(int64_t)t * C + c];
```

Two details matter. The grid has `ceil(n / 256)` blocks of 256 threads, so unless n happens to be a multiple of 256 the last block has threads with no element; the `idx >= n` guard sends them home. And the index is 64-bit: GPT-2 small with B = 8 and T = 1024 has 6.3 million outputs, far below the 32-bit limit, but B = 64, T = 4,096 and C = 8,192 already make 2^31 elements, one past the largest `int`. The wider index costs nothing next to a memory access.

A worked example with B = 2, T = 3, C = 4 (24 outputs, all in the first block):

| Thread idx | **bt = idx / 4** | **c = idx % 4** | **t = bt % 3** |
| --- | --- | --- | --- |
| **0 to 3** | 0 | 0 to 3 | 0 |
| **4 to 7** | 1 | 0 to 3 | 1 |
| **12 to 15** | 3 | 0 to 3 | 0 |
| **20 to 23** | 5 | 0 to 3 | 2 |

Row 3 is the first token of the second sequence, so its position is 0 again: every sequence in the batch starts its positions over.

## Adding positional embeddings

Attention, the layer that mixes information between tokens, has no built-in sense of order: apart from the causal mask, shuffling the tokens it can see would not change what it computes for each of them. Word order has to be put into the vectors. GPT-2 does that with a second learned table, `wpe` ("word position embeddings"), with one row per position up to the block size (1,024 in GPT-2), and **adds** row `t` to the token's row.

Adding instead of concatenating keeps the width at C, so every later layer has the same shape whatever the position scheme. The model can still separate the two signals, because both tables are learned together and the network is free to use different directions of the C-dimensional space for "which token" and "where".

<figure class="diagram" markdown="0">
<ol class="flow">
<li class="step-1"><strong>Token id</strong><span>tokens[b, t] from the batch</span></li>
<li class="step-2"><strong>Token row</strong><span>wte[tok, :], C floats</span></li>
<li class="step-2"><strong>Position row</strong><span>wpe[t, :], C floats</span></li>
<li class="step-3"><strong>Sum</strong><span>out[b, t, :], input to block 1</span></li>
</ol>
<figcaption class="diagram-caption">Each output row is the sum of two table rows, chosen by the token id and by the position.</figcaption>
</figure>

`wpe` is allocated for the longest sequence the model supports, but a batch may be shorter. Only the first T rows are read, so the same table serves any T up to the block size, and the test suite checks exactly that case.

<div class="callout callout-key" markdown="1">
**Key idea.** The position is `t`, not `b * T + t`. Every sequence in a batch reuses the same T position rows, which is why one `wpe` row is read by B different output rows.
</div>

## Memory access patterns

The kernel does one addition per output and moves 8 to 12 bytes for it: a float read from `wte` and a float written to `out`, plus a float from `wpe` that is often served from cache. Arithmetic is free by comparison; **this kernel is limited by memory traffic**, so the question is how efficiently each warp's accesses are served.

A warp is 32 threads that issue their loads together. When the 32 addresses fall in consecutive 4-byte words, the hardware serves them as one 128-byte stretch: the access is **coalesced**. When they are scattered, each 4-byte read pulls in a whole 32-byte sector, and most of the bytes fetched are thrown away.

With `c = idx % C`, consecutive threads take consecutive channels of the same row. A warp reads 32 neighboring floats of one `wte` row, 32 neighboring floats of one `wpe` row, and writes 32 neighboring floats of `out`. All threads in the warp usually read the same id, which the hardware serves as one broadcast. The gather from `wte` jumps to a random row for every token, but inside the row the access is contiguous, and a GPT-2 row of 768 floats is 3 KB.

| Mapping | **Warp reads in wte** | **Warp writes in out** |
| --- | --- | --- |
| **c fastest** (library) | 32 neighbors in one row | 128 contiguous bytes |
| **bt fastest** (bench only) | 32 floats in 32 rows | 32 floats 3 KB apart |

`bench/bench_embedding.cu` times both mappings on GPT-2 small sizes (B = 8, T = 1024, C = 768, V = 50,257). The strided variant computes the same values, and it passes the same correctness check before it is timed; only the order of threads changes:

`bench/bench_embedding.cu`

```cpp
  int c = (int)(idx / BT);
  int64_t bt = idx % BT;
  int t = (int)(bt % T);
  int tok = tokens[bt];
  float v = (tok < 0 || tok >= V) ? NAN : wte[(int64_t)tok * C + c] + wpe[(int64_t)t * C + c];
  out[bt * C + c] = v;
```

<div class="callout callout-tip" markdown="1">
**Performance note.** Expect the coalesced kernel to reach a large fraction of the peak bandwidth the bench prints on its first line, and the strided one to be several times slower. That expectation comes from how the hardware serves memory, not from a measurement: run the bench and compare the two GB/s values yourself.
</div>

## How it's tested

The CPU reference in `ref/embedding_ref.hpp` is three plain nested loops over b, t and c with no flat-index arithmetic, so it does not share the kernel's index math. Every comparison uses **tolerance 0**: each output is one FP32 addition of the same two inputs on both sides, IEEE 754 rounds a single add the same way on CPU and GPU, and there is no multiply that could be fused into an FMA.

| Test | **Case** | **Pass condition** |
| --- | --- | --- |
| **shape/** | 5 shapes, B·T·C from 1 to 197,890, none a multiple of 256 | Bit-exact vs reference |
| **rows/** | Tables built so each output is a known formula | Exact known values; positions added |
| **wpe/** | wpe with 16 rows, T = 5 | Only the first T rows used |
| **ids/** | Ids −1 and V in the batch | NaN rows, other rows exact |
| **batch/** | A batch from Day 4's `BatchSampler` | Bit-exact via `DeviceBatch` |

The known-value test uses `wte[v, c] = 1000 v + c` and `wpe[t, c] = −c − 0.5`, so every output must be exactly `1000 × tok − 0.5`. A wrong row, a wrong channel or a missing position term changes the value, and the batch includes the first and last ids and repeated tokens.

## Run it yourself

The pipeline that ships this series has no GPU: this code was **compiled and reviewed, but not yet run on a GPU**. In a fresh Colab or Kaggle notebook with a T4:

```bash
!git clone https://github.com/leoengufmg/cloud-data-blog.git
%cd cloud-data-blog/projects/minigpt-cuda
!cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
!ctest --test-dir build --output-on-failure
!./build/test_embedding
!./build/bench_embedding
```

`ctest` should report its five tests as passed. `test_embedding` prints one `PASS` or `FAIL` line per case, with `max_err=0.000e+00` on the numeric comparisons, and ends with `ALL PASS`.

`bench_embedding` first prints the GPU name and its theoretical peak bandwidth, then `check/embedding` and `check/strided` lines, then one row per kernel. Read the **median_ms** and **GB/s** columns: compare the GB/s of `embedding` with the peak, and the two kernels with each other. Run it twice before trusting the numbers.

The code is on GitHub: [`src/kernels/embedding.cu`](https://github.com/leoengufmg/cloud-data-blog/blob/main/projects/minigpt-cuda/src/kernels/embedding.cu), [`ref/embedding_ref.hpp`](https://github.com/leoengufmg/cloud-data-blog/blob/main/projects/minigpt-cuda/ref/embedding_ref.hpp), [`tests/test_embedding.cu`](https://github.com/leoengufmg/cloud-data-blog/blob/main/projects/minigpt-cuda/tests/test_embedding.cu) and [`bench/bench_embedding.cu`](https://github.com/leoengufmg/cloud-data-blog/blob/main/projects/minigpt-cuda/bench/bench_embedding.cu).

## Key takeaways

- An embedding lookup is a **row read**, not a one-hot matrix multiply.
- **One thread per output**, with a guard for the partial last block.
- Position rows are **added**, and every sequence restarts at t = 0.
- Make **channels the fastest index** so every warp access is coalesced.
- Bad ids become **NaN rows**, never out-of-bounds reads.

## Next

Day 6 writes the backward pass: gradients for `wte` and `wpe`, where repeated tokens make threads collide and `atomicAdd` becomes necessary.
