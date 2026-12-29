---
layout: post
title: "Register tiling: several outputs per thread"
description: "minigpt.cu adds a register-tiled matmul: each thread keeps a 4 x 4 block of outputs in registers, tiles load as float4, and an optional cuBLAS baseline shows how far is left to go."
date: 2026-12-29 07:00:00 -0300
lang: en
categories: [en]
series: minigpt-cuda
series_day: 10
domains: [Core kernels]
tags: [cuda, gpu, llm, open-source]
---

Yesterday's tiled matmul moved the reuse of a and b from global memory into shared memory. Today minigpt.cu takes the next step: a **register-tiled** kernel in which every thread computes a 4 × 4 block of outputs and keeps all 16 running sums in registers. It joins the naive and tiled kernels behind the same function, and a new benchmark can time it against cuBLAS when you turn that on.

Below: why one output per thread leaves the arithmetic units waiting, how a 4 × 4 register block quadruples the work per shared-memory read, how tiles are loaded with 16-byte vector loads (and what happens when they cannot be), and how to compare the result fairly with cuBLAS.

<!--more-->

## Arithmetic intensity per thread

On Day 9 every thread computed one output. For each k it read one value of a and one of b from shared memory and did one multiply-add: two reads for one FMA. The global-memory problem was solved, but the same ratio reappeared one level down.

A rough model of one Turing SM (the T4's architecture) shows why that matters. Shared memory serves one 128-byte request per clock, one 4-byte word per bank, while the FP32 units can do 64 FMAs per clock. In the Day 9 loop a warp needs two shared-memory requests (one broadcast of a, one row of b) for 32 FMAs, so shared memory caps it at about 16 FMAs per clock: a quarter of what the units could do.

The way out is to give each thread more outputs. A thread that owns a TM × TN block reads TM values of a and TN values of b per k and combines them into TM · TN products:

| Outputs per thread | **Reads per k** | **FMAs per k** | **FMA per read** | **Accumulators** |
| --- | --- | --- | --- | --- |
| **1 × 1 (Day 9)** | 2 | 1 | 0.5 | 1 |
| **2 × 2** | 4 | 4 | 1 | 4 |
| **4 × 4 (today)** | 8 | 16 | 2 | 16 |
| **8 × 8** | 16 | 64 | 4 | 64 |

The ratio TM · TN / (TM + TN) grows with the block, but so does the number of registers each thread holds. Today's kernel picks 4 × 4: four times Day 9's ratio, 16 accumulators that leave room for everything else. It is selected like the other two:

`src/kernels/matmul.cuh`

```cpp
enum class MatmulKernel {
  Naive,  // one thread per output, every operand read from global memory (Day 8)
  Tiled,  // one thread per output, 32 x 32 tiles of a and b staged in shared memory (Day 9)
  RegTiled,  // 4 x 4 outputs per thread held in registers, 64 x 64 per block (Day 10)
};
```

<div class="callout callout-key" markdown="1">
**Key idea.** Tiling in shared memory fixes reuse across threads. Tiling in registers fixes reuse inside a thread: each value read from shared memory feeds four multiply-adds instead of one.
</div>

## Register blocking

A block is 16 × 16 = 256 threads, and each thread owns 4 × 4 outputs, so a block covers a **64 × 64** tile of out. It walks k in steps of 16, staging a 64 × 16 slice of a and a 16 × 64 slice of b in shared memory. Per step that is 8 KB loaded from global memory for 131,072 FLOPs: **16 FLOP per byte**, twice Day 9's 8, because a bigger output tile reuses each loaded value more.

The heart of the kernel is the inner loop. For each k a thread copies its four values of a and four of b into small arrays, then does the 16 multiply-adds:

`src/kernels/matmul.cu`

```cpp
    for (int k = 0; k < kRtBK; ++k) {
      float af[kRtTM], bf[kRtTN];  // 8 shared-memory reads feed 16 multiply-adds
#pragma unroll
      for (int i = 0; i < kRtTM; ++i) af[i] = a_tile[k][ty + i * kRtTY];
#pragma unroll
      for (int j = 0; j < kRtTN; ++j) bf[j] = b_tile[k][tx + j * kRtTX];
#pragma unroll
      for (int i = 0; i < kRtTM; ++i)
#pragma unroll
        for (int j = 0; j < kRtTN; ++j) acc[i][j] += af[i] * bf[j];
    }
```

Thread (tx, ty) does not own four adjacent rows and columns. It owns rows ty, ty + 16, ty + 32, ty + 48 and columns tx, tx + 16, tx + 32, tx + 48 of the block. With that **strided ownership**, a warp (16 values of tx, two of ty) reads 16 consecutive floats of `b_tile`, each shared by two threads, and two adjacent floats of `a_tile`: no bank conflicts in the inner loop.

In the same model as above, a warp now needs 8 shared-memory requests for 512 FMAs: 64 FMAs per request-clock, as many as the FP32 units can do, instead of a quarter of that. Other limits take over (instruction issue, latency, occupancy), which is why this is a model and not a promise.

<figure class="diagram" markdown="0">
<ol class="flow">
<li class="step-1"><strong>Load one k step</strong><span>one float4 of a and one of b per thread</span></li>
<li class="step-2"><strong>__syncthreads</strong><span>both tiles complete</span></li>
<li class="step-2"><strong>16 k values</strong><span>8 shared reads, 16 FMAs each</span></li>
<li class="step-3"><strong>__syncthreads, then write</strong><span>16 outputs per thread, bounds-checked</span></li>
</ol>
<figcaption class="diagram-caption">One block, one k step of 16: two barriers per step, as on Day 9.</figcaption>
</figure>

The barrier rules are unchanged from Day 9: no early return, a k loop whose trip count depends only on K, zeros for anything outside the matrix. Only the final write checks bounds, element by element, so a block at the edge (M = 70 leaves 6 valid rows in the second block) writes just its valid outputs.

<div class="callout callout-trap" markdown="1">
**Common trap.** `acc` only lives in registers if every index into it is known at compile time. Registers cannot be indexed at run time, so a loop the compiler cannot unroll turns `acc[i][j]` into local memory, which is slow off-chip memory, and the gain disappears. Constant bounds and `#pragma unroll` keep it in registers; `nvcc -Xptxas -v` reports spills.
</div>

## Vectorized tile loads

Each k step loads 64 × 16 = 1,024 floats of a and 1,024 of b, and the block has 256 threads: exactly **four floats each**, one 16-byte `float4` load instead of four 4-byte loads. Fewer, wider instructions leave more issue slots for the FMAs.

A float4 load has two conditions: the address must be a multiple of 16 bytes, and all four floats must belong to the matrix. The kernel uses it only when K and N are multiples of 4 and both pointers are 16-byte aligned. Then every chunk starts at a multiple of 4 and is either fully inside the matrix or fully outside. Otherwise it falls back to four scalar loads, each with its own bounds check:

`src/kernels/matmul.cu`

```cpp
template <bool kVec>
__device__ __forceinline__ float4 load4(const float* x, int64_t r, int64_t c, int64_t rows,
                                        int64_t cols) {
  if constexpr (kVec) {
    if (r < rows && c < cols) return *reinterpret_cast<const float4*>(x + r * cols + c);
    return make_float4(0.f, 0.f, 0.f, 0.f);
  } else {
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = (r < rows && c + i < cols) ? x[r * cols + c + i] : 0.f;
    return make_float4(v[0], v[1], v[2], v[3]);
  }
}
```

The host picks the path once per call and launches one of two template instances. The check is a public function, `matmul_regtiled_vector_loads`, so the tests can confirm which path each case really takes. All four GPT-2 small shapes take the vector path.

Loading a is the subtle part. The inner loop wants the four values of a for one k next to each other, so `a_tile` is stored **transposed**: `a_tile[k][i]`. A warp's loader threads cover 8 rows × 4 chunks, and each thread scatters its float4 into four rows of `a_tile`. With a row length of 64, all 32 threads of a warp would land in only 8 banks:

| Row length | **Bank of a store** | **Distinct banks** | **Result** |
| --- | --- | --- | --- |
| **64** | r | 8 | 4-way conflict |
| **66 (used)** | 8c + 2q + r | 32 | Conflict-free |

Here r = 0..7 is the row, c = 0..3 the chunk and q the float within it. Two extra floats per row (128 bytes per tile) spread the stores across all 32 banks, and the reads stay conflict-free because they are scalar and need no alignment.

## Comparing with cuBLAS

A hand-written kernel needs a reference point, and cuBLAS SGEMM is the standard one. It stays optional, as `CONTRIBUTING.md` requires: a CMake option, off by default, adds it to one benchmark only:

`CMakeLists.txt`

```cmake
option(MINIGPT_WITH_CUBLAS "Add a cuBLAS SGEMM baseline to bench_matmul_regtiled" OFF)
if(MINIGPT_WITH_CUBLAS AND TARGET bench_matmul_regtiled)
  find_package(CUDAToolkit REQUIRED)
  target_compile_definitions(bench_matmul_regtiled PRIVATE MINIGPT_WITH_CUBLAS)
  target_link_libraries(bench_matmul_regtiled PRIVATE CUDA::cublas)
endif()
```

cuBLAS assumes column-major storage, and our matrices are row-major. A row-major matrix read as column-major is its transpose, so instead of transposing anything the benchmark asks cuBLAS for outᵀ = bᵀ · aᵀ, which is the same memory as out:

`bench/bench_matmul_regtiled.cu`

```cpp
static void cublas_matmul(cublasHandle_t h, float* out, const float* a, const float* b, int M,
                          int K, int N) {
  const float alpha = 1.f, beta = 0.f;
  CUBLAS_CHECK(cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha, b, N, a, K, &beta, out,
                           N));
}
```

To keep the comparison fair, every kernel in this benchmark runs **without bias** (SGEMM has no bias term, and the bias is under 0.07% of the FLOPs), the handle is set to plain FP32 math, and cuBLAS output goes through the same correctness check as ours before it is timed. The benchmark also times a fourth variant, `reg-scalar`: the register-tiled kernel on a copy of b shifted by one float, which forces the scalar-load path and isolates what float4 buys.

<div class="callout callout-tip" markdown="1">
**Performance note.** Expect the register-tiled kernel to beat Day 9's, and cuBLAS to stay ahead of both. cuBLAS chooses among many hand-tuned kernels per GPU and shape, with larger tiles, overlapped loads and careful instruction scheduling, none of which this kernel has yet. These are predictions, not measurements.
</div>

## How it's tested

The CPU reference is unchanged: the textbook triple loop in `ref/matmul_ref.hpp`, summed in **double** and rounded once. Each thread still adds its K terms in order from k = 0, and padded terms are 0 × 0, exact zeros, so the Day 8 bound applies: every element within γ(K + 2) · s of the reference, with u = 2⁻²⁴, γ(j) = j·u / (1 − j·u) and s the sum of the absolute values of the terms.

| Test | **Case** | **Pass condition** |
| --- | --- | --- |
| **random/vec/** | 8 shapes (64³, 65x68x132, 70x1000x8, 64x768x256 …), ± bias | Within γ(K + 2) · s, vector path taken |
| **random/scalar/** | 12 shapes (63³, 65³, 127x17x129, 1x1001x1 …), ± bias; 2 shifted pointers | Within γ(K + 2) · s, scalar path taken |
| **exact/** | Integers in [−2, 2], 6 cases on both paths | Bit-exact |
| **known/, identity/** | 2x3x2 by hand; 45x68 · I | Exact values; bit-exact copy |
| **empty-k/, empty/** | K = 0; M or N = 0 | Bias or zeros; no launch |

Every case that writes an output also checks 7 guard floats past the end of out, so an edge block that writes outside the matrix fails.

## Run it yourself

The pipeline that ships this series has no GPU: this code was **compiled and reviewed, but not yet run on a GPU**. In a fresh Colab or Kaggle notebook with a T4:

```bash
!git clone https://github.com/leoengufmg/cloud-data-blog.git
%cd cloud-data-blog/projects/minigpt-cuda
!cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
!ctest --test-dir build --output-on-failure
!./build/test_matmul_regtiled
!./build/bench_matmul_regtiled
!cmake -B build -DMINIGPT_WITH_CUBLAS=ON && cmake --build build -j
!./build/bench_matmul_regtiled
```

`ctest` should report ten tests as passed. `test_matmul_regtiled` prints one line per case, such as `random/vec/65x68x132+bias PASS max err/tol=…` or `exact/scalar/70x64x68+bias+shift PASS`, and ends with `ALL PASS`.

The first `bench_matmul_regtiled` run prints the GPU name, `cuBLAS baseline: off`, twelve `check/` lines (three kernels × four shapes), a timing row per kernel and shape, and a table of ratios: `tiled/reg` above 1 means register tiling is faster, `reg-scalar/reg` above 1 means float4 loads help. The second run, after rebuilding with the option, adds `cublas` rows and a `reg % of cublas` column: our throughput as a share of cuBLAS's.

Read **GFLOP/s** and the ratios, run the benchmark twice, and compare with your GPU's FP32 peak from its datasheet.

The code is on GitHub: [`src/kernels/matmul.cu`](https://github.com/leoengufmg/cloud-data-blog/blob/main/projects/minigpt-cuda/src/kernels/matmul.cu), [`tests/test_matmul_regtiled.cu`](https://github.com/leoengufmg/cloud-data-blog/blob/main/projects/minigpt-cuda/tests/test_matmul_regtiled.cu) and [`bench/bench_matmul_regtiled.cu`](https://github.com/leoengufmg/cloud-data-blog/blob/main/projects/minigpt-cuda/bench/bench_matmul_regtiled.cu).

## Key takeaways

- One output per thread makes **shared memory** the bottleneck.
- A **4 × 4 register block** gives 2 FMAs per shared read, four times Day 9.
- **Strided ownership** keeps the inner loop free of bank conflicts.
- **float4 loads** need alignment and K, N multiples of 4; others fall back.
- A **transposed** a tile with rows of 66 floats keeps its stores conflict-free.
- **cuBLAS** is an optional, fair baseline: same shapes, no bias, checked first.

## Next

Day 11 turns to training: the matmul backward pass, with dA = dC · Bᵀ, dB = Aᵀ · dC and the bias gradient as a column sum, checked against finite differences.
