---
layout: post
title: "Tiled matrix multiply with shared memory"
description: "minigpt.cu adds a tiled matmul next to the naive one: 32 x 32 tiles staged in shared memory, barriers that every thread reaches, and tests on shapes that do not fill a tile."
date: 2026-12-28 07:00:00 -0300
lang: en
categories: [en]
series: minigpt-cuda
series_day: 9
domains: [Core kernels]
tags: [cuda, gpu, llm, open-source]
---

Yesterday's naive matmul gave every output its own thread and let every thread fetch its own copy of the data. Today minigpt.cu adds a second kernel next to it: a **tiled** matmul, where a block of threads copies a 32 × 32 tile of each input into shared memory once and then reads from there 32 times. Both kernels stay in the library, and the caller picks one with a new argument.

Below: why tiling cuts global memory traffic, how 1,024 threads load a tile together, where the two `__syncthreads` go and why both are needed, and how the shared-memory layout avoids bank conflicts.

<!--more-->

## Data reuse through tiling

The Day 8 kernel requests about **0.5 FLOP per byte** from global memory, while matmul offers hundreds of FLOPs per compulsory byte. The gap is reuse: each value of b is needed by all M rows of the output, and the naive kernel asks for it once per thread that needs it.

Tiling makes that reuse explicit. Split the output into 32 × 32 tiles and give each tile to one block. To compute its tile, the block needs a strip of 32 rows of a and a strip of 32 columns of b. It walks along k in steps of 32: copy one 32 × 32 tile of a and one of b into shared memory, let every thread do 32 multiply-adds from there, move on.

The caller chooses the kernel with an enum. The default stays `Naive`, so every Day 8 call compiles and behaves as before:

`src/kernels/matmul.cuh`

```cpp
// Which kernel computes the product. Both give out = a · b (+ bias) with FP32 accumulation.
enum class MatmulKernel {
  Naive,  // one thread per output, every operand read from global memory (Day 8)
  Tiled,  // one thread per output, 32 x 32 tiles of a and b staged in shared memory (Day 9)
};
```

Counting per block and per tile step makes the gain concrete:

| Quantity | **Naive (per warp, per k)** | **Tiled (per block, per step)** |
| --- | --- | --- |
| **Floats loaded** | 32 of b + 1 of a | 1,024 of a + 1,024 of b |
| **Bytes requested** | 132 | 8,192 |
| **FLOPs** | 64 | 65,536 |
| **FLOP per byte** | ~0.5 | 8 |

Per thread, the change is simpler still: the naive kernel issues 2K global loads per output, the tiled one 2K / 32. The bytes ratio is about 16 rather than 32 because the naive kernel already shared each read of a across the warp as a broadcast.

<div class="callout callout-key" markdown="1">
**Key idea.** A tile loaded into shared memory once is read by 32 threads. That raises the FLOPs per global byte from about 0.5 to 8, turning reuse the caches might provide into reuse the code guarantees.
</div>

## Loading tiles cooperatively

The block has 32 × 32 = 1,024 threads, one per element of the output tile, so loading a tile is one element per thread. Thread (tx, ty) copies a[row, k0 + tx] into `a_tile[ty][tx]` and b[k0 + ty, col] into `b_tile[ty][tx]`:

`src/kernels/matmul.cu`

```cpp
  for (int64_t k0 = 0; k0 < K; k0 += kTile) {
    // One element of each tile per thread; consecutive tx read consecutive addresses.
    // Outside the matrix the thread stores 0. Where k0 + k >= K both tiles hold 0, so for
    // every valid output the padded terms are 0 * 0: an exact zero, no rounding.
    const int64_t ka = k0 + tx, kb = k0 + ty;
    a_tile[ty][tx] = (m < M && ka < K) ? a[m * K + ka] : 0.f;
    b_tile[ty][tx] = (kb < K && n < N) ? b[kb * N + n] : 0.f;
    __syncthreads();  // both tiles complete before anyone reads them
    for (int k = 0; k < kTile; ++k) acc += a_tile[ty][k] * b_tile[k][tx];
    __syncthreads();  // everyone done reading before the next step overwrites the tiles
  }
```

A warp is one row of the block: fixed ty, tx from 0 to 31. Its load from a touches 32 consecutive floats of one row, and its load from b 32 consecutive floats of one row of b. With K and N multiples of 32, as in every GPT-2 layer, both are single 128-byte segments; otherwise a load can straddle two, as Day 8's reads of b could.

Shapes that do not fill a tile are handled by **zero-filling**, not by skipping. A thread whose element falls outside a or b stores 0, so the inner loop can always run 32 steps. Where k0 + k ≥ K, both tiles hold 0, and the extra terms are 0 × 0: exact zeros that add no rounding. A worked example with the test shape 33 × 33 × 33:

<figure class="diagram" markdown="0">
<ol class="flow">
<li class="step-1"><strong>Grid 2 × 2 blocks</strong><span>⌈33 / 32⌉ tiles in each direction</span></li>
<li class="step-2"><strong>Step 1: k = 0..31</strong><span>full tiles, zeros where rows or columns pass 33</span></li>
<li class="step-2"><strong>Step 2: k = 32..63</strong><span>only k = 32 is real; 31 columns are zeros</span></li>
<li class="step-3"><strong>Corner block</strong><span>1 of its 1,024 threads writes an output</span></li>
</ol>
<figcaption class="diagram-caption">Partial tiles are padded with zeros so every thread runs the same loop.</figcaption>
</figure>

Each tile is 32 × 32 × 4 bytes = 4 KB, so a block uses 8 KB of shared memory, well under the 48 KB a block can allocate statically.

## __syncthreads correctness

Shared memory is written by some threads and read by others, so the block needs barriers. The loop has two, and each prevents a different race:

| Barrier | **Prevents** | **Without it** |
| --- | --- | --- |
| **After the loads** | Read before write | A thread reads a tile element another warp has not stored yet |
| **After the inner loop** | Write before read | A fast warp loads step k0 + 32 over data a slow warp still reads |

The second barrier is the easy one to forget, because the kernel often still passes small tests without it: the race only shows when warps drift apart.

The other rule is that `__syncthreads()` must be reached by **every thread of the block**, the same number of times. A barrier inside a branch that some threads skip is undefined behavior; in practice the block can hang or compute garbage. Two choices in the kernel guarantee it:

- **No early return.** The naive kernel returns at once when `m >= M || n >= N`. The tiled kernel cannot: an out-of-range thread still has to load its share of the tile and reach both barriers. It only skips the final write.
- **A uniform loop.** The trip count of the k0 loop depends on K alone, so every thread runs it the same number of times.

<div class="callout callout-trap" markdown="1">
**Common trap.** Copying the naive kernel's `if (m >= M || n >= N) return;` to the top of the tiled kernel looks harmless. For shapes that are multiples of 32 no thread takes it, so the bug hides until an edge tile appears, which is why the tests use 31, 33 and 65.
</div>

## Bank conflicts and padding

Shared memory is split into 32 **banks**, each 4 bytes wide; consecutive floats live in consecutive banks, so float i sits in bank i mod 32. A warp's access is served in one pass when its 32 threads hit 32 different banks, or the same address (a broadcast). Two different addresses in one bank serialize: an n-way conflict costs n passes.

With a warp spanning one row ty, here is every shared-memory access the kernel makes:

| Access | **Float index** | **Banks hit** | **Result** |
| --- | --- | --- | --- |
| **Store [ty][tx]** | 32·ty + tx | tx: 32 distinct | Conflict-free |
| **Read a_tile[ty][k]** | 32·ty + k | One address | Broadcast |
| **Read b_tile[k][tx]** | 32·k + tx | tx: 32 distinct | Conflict-free |
| **Column read [tx][k]** | 32·tx + k | All bank k | 32-way conflict |

The last row is not in our kernel; it is what happens when a warp walks down a column of a tile, as it would with the thread roles swapped or with a transposed tile. Every address is a multiple of 32 apart, so all 32 land in the same bank.

The standard fix is **padding**: declare the tile as `[32][33]`. The row stride becomes 33, the column read touches index 33·tx + k, and its bank (tx + k) mod 32 differs for every thread. One unused column per tile, 128 bytes, turns 32 serialized passes into one.

This kernel does not need it. Its layout keeps every warp on a row, so the tiles stay at `[32][32]`, and a comment in the code says why. Kernels that read tiles down their columns, as register-tiled versions often do, are where padding or a transposed layout earns its place.

<div class="callout callout-tip" markdown="1">
**Performance note.** Expect the tiled kernel to beat the naive one, but not to approach the FP32 peak: 8 FLOP per global byte is still below a T4's balance point of about 25, and each FMA now needs up to two shared-memory reads. With 1,024-thread blocks, a T4 also fits only one block per SM, so barrier waits are not hidden by another block. These are predictions from the counts above, not measurements.
</div>

## How it's tested

The CPU reference is the same as Day 8: the textbook triple loop in `ref/matmul_ref.hpp`, summed in **double** and rounded once, with no tiles. The new test runs **both kernels on the same inputs** and checks each one against it.

Random cases use the Day 8 bound: every element within γ(K + 2) · s of the reference, where u = 2⁻²⁴, γ(j) = j·u / (1 − j·u) and s is the sum of the absolute values of the terms. Tiling changes the order of nothing (each thread still adds its K terms from k = 0 upwards), and the padded terms are exact zeros, so the same bound holds.

| Test | **Case** | **Pass condition** |
| --- | --- | --- |
| **random/** | 15 shapes (31³, 32³, 33³, 63x64x65, 1x1000x1, 2000x3x5 …), ± bias, both kernels | Within γ(K + 2) · s |
| **exact/** | Integers in [−2, 2], 4 shapes, both kernels | Bit-exact |
| **known/** | 2x3x2 by hand, with bias | Exact values |
| **identity/** | 45x37 · I (two k tiles) | Bit-exact copy |
| **empty-k/, empty/** | K = 0; M or N = 0 | Bias or zeros (K = 0); no launch (M or N = 0) |

Every case that writes an output also has 7 guard floats past the end of out that must come back unchanged, so an edge tile that writes outside the matrix fails.

## Run it yourself

The pipeline that ships this series has no GPU: this code was **compiled and reviewed, but not yet run on a GPU**. In a fresh Colab or Kaggle notebook with a T4:

```bash
!git clone https://github.com/leoengufmg/cloud-data-blog.git
%cd cloud-data-blog/projects/minigpt-cuda
!cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
!ctest --test-dir build --output-on-failure
!./build/test_matmul_tiled
!./build/bench_matmul_tiled
```

`ctest` should now report nine tests as passed. `test_matmul_tiled` prints one line per kernel and case, such as `tiled/random/33x33x33+bias PASS max err/tol=…` and `naive/exact/1x4097x3+bias PASS`, and ends with `ALL PASS`.

`bench_matmul_tiled` prints the GPU name, eight `check/` lines (two kernels × four shapes), then a timing row per kernel and shape, from `naive qkv` to `tiled mlp proj`. It ends with the speedup per shape: naive median time divided by tiled median time.

Read **GFLOP/s** and the speedup lines. Divide GFLOP/s by your GPU's FP32 peak to see how much of the hardware each kernel uses, and run the benchmark twice before trusting the numbers.

The code is on GitHub: [`src/kernels/matmul.cu`](https://github.com/leoengufmg/cloud-data-blog/blob/main/projects/minigpt-cuda/src/kernels/matmul.cu), [`tests/test_matmul_tiled.cu`](https://github.com/leoengufmg/cloud-data-blog/blob/main/projects/minigpt-cuda/tests/test_matmul_tiled.cu) and [`bench/bench_matmul_tiled.cu`](https://github.com/leoengufmg/cloud-data-blog/blob/main/projects/minigpt-cuda/bench/bench_matmul_tiled.cu).

## Key takeaways

- **Tiling** turns reuse left to the caches into reuse the code guarantees.
- Each thread does one coalesced load per **32 × 32 tile**.
- Global traffic drops from ~0.5 to **8 FLOP per byte** requested.
- **Zero-filled** partial tiles keep the loop uniform and add exact zeros.
- Two barriers per step, **reached by every thread**: no early return.
- Row-wise shared access is **conflict-free**; column reads need padding.

## Next

Day 10 moves the reuse one level closer to the arithmetic: each thread computes a small block of outputs held in registers, raising the work done per shared-memory read, with an optional cuBLAS baseline to compare against.
