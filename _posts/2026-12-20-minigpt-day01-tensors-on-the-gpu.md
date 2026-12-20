---
layout: post
title: "Tensors on the GPU: shapes, strides and device memory"
description: "minigpt.cu gets its first building block: a tiny Tensor view with shapes up to 4D and strides over owned GPU memory, plus strided fill, copy and host transfers."
date: 2026-12-20 07:00:00 -0300
lang: en
categories: [en]
series: minigpt-cuda
series_day: 1
domains: [Foundations]
tags: [cuda, gpu, llm, open-source]
---

minigpt.cu is a small GPT trained from scratch in C++ and CUDA, and today it gets its first real feature: a `Tensor` type. Every later kernel, from embeddings to AdamW, reads and writes shaped arrays, so the project needs one honest way to say "this pointer, viewed as this shape". Below: why the type is tiny, how strides work, who owns the memory, and how data crosses between host and device.

<!--more-->

## Why a tiny Tensor type

Frameworks like PyTorch have a tensor class that does almost everything: it owns memory, tracks gradients, knows its device and dtype, and dispatches hundreds of operations. minigpt.cu needs much less, and every extra feature would hide what the kernels are doing.

So the project splits two jobs that frameworks usually merge. `DeviceBuffer<float>` (from the project skeleton) **owns** a GPU allocation. `Tensor` is only a **view**: a pointer, a number of dimensions, a shape and strides. Copying a `Tensor` copies a few dozen bytes and never touches GPU memory.

| Piece | **Owns memory?** | **What it knows** |
| --- | --- | --- |
| **DeviceBuffer&lt;float&gt;** | Yes, frees it in its destructor | Pointer and element count |
| **Tensor** | No | Pointer, ndim (1 to 4), shape, strides |
| **tensor_ops.cu** | No | How to fill, copy and transfer any view |

Here is the type, minus two of its helper methods. Shapes go up to 4D because the largest tensors in a GPT are (batch, heads, time, head size) in attention.

`src/tensor.cuh`

```cpp
struct Tensor {
  float* data = nullptr;                 // address of element (0, 0, 0, 0)
  int ndim = 0;                          // 1 to 4
  int64_t shape[kMaxDims] = {1, 1, 1, 1};
  int64_t strides[kMaxDims] = {0, 0, 0, 0};  // in elements, not bytes

  __host__ __device__ int64_t numel() const {
    int64_t n = 1;
    for (int d = 0; d < ndim; ++d) n *= shape[d];
    return n;
  }
```

Because it is a plain struct with fixed-size arrays, a `Tensor` can be passed **by value** as a kernel argument. No extra allocation, no copy of metadata to the device before a launch.

<div class="callout callout-key" markdown="1">
**Key idea.** Ownership and layout are different questions. The buffer answers "who frees this memory?"; the view answers "which float is element (b, t, c)?". Keeping them apart makes both easy to reason about.
</div>

## Row-major layout and strides

GPU memory is a flat array of floats. A shape like (2, 3, 4, 5) is an interpretation of that array, and **strides** define it: stride *d* is how many elements you skip when index *d* grows by one. The offset of an element is the dot product of its coordinates with the strides.

In **row-major** order the last dimension is contiguous (stride 1), and each earlier stride is the product of all the sizes after it. `make_tensor` computes exactly that:

`src/tensor.cuh`

```cpp
  int64_t stride = 1;
  for (int k = t.ndim - 1; k >= 0; --k) {
    t.strides[k] = stride;
    stride *= t.shape[k];
  }
```

A worked example with shape (2, 3, 4, 5), which the test checks:

| Dimension | **Size** | **Stride** | **Index of element (1, 2, 3, 4)** |
| --- | --- | --- | --- |
| **0** | 2 | 60 | 1 × 60 = 60 |
| **1** | 3 | 20 | 2 × 20 = 40 |
| **2** | 4 | 5 | 3 × 5 = 15 |
| **3** | 5 | 1 | 4 × 1 = 4 |

The offset is 60 + 40 + 15 + 4 = 119, the last of the 120 elements, as expected.

Strides become interesting when they are **not** row-major. `transpose(t, 1, 3)` swaps two sizes and their strides; `slice(t, dim, start, len)` moves the pointer and shrinks one size. Neither moves any data. Both usually produce **non-contiguous views** (slicing the first dimension keeps a view contiguous), the same trick PyTorch uses for `transpose` and indexing, and attention will need it to split heads later in the roadmap.

`src/tensor.cuh`

```cpp
inline Tensor transpose(Tensor t, int d0, int d1) {
  TENSOR_CHECK(d0 >= 0 && d0 < t.ndim && d1 >= 0 && d1 < t.ndim,
               "bad transpose dims");
  int64_t s = t.shape[d0];  t.shape[d0] = t.shape[d1];  t.shape[d1] = s;
  int64_t st = t.strides[d0]; t.strides[d0] = t.strides[d1]; t.strides[d1] = st;
  return t;
}
```

Transposing dimensions 1 and 3 of the (2, 3, 4, 5) tensor gives shape (2, 5, 4, 3) with strides (60, 1, 5, 20). Walking it in logical order now jumps around memory, which matters for speed (see the note in the last topic section) but not for correctness.

<div class="callout callout-trap" markdown="1">
**Common trap.** Strides here count **elements**, not bytes. NumPy reports strides in bytes, so a float32 array of shape (3, 4) shows (16, 4) there and (4, 1) in minigpt.cu.
</div>

## Owning device memory with RAII

`DeviceBuffer<T>` was written in the project skeleton: it calls `cudaMalloc` in its constructor, `cudaFree` in its destructor, and is move-only, so an allocation always has exactly one owner and is freed exactly once, even on an early return. Today's addition is the bridge from a buffer to a view, which refuses shapes that do not fit:

`src/tensor.cuh`

```cpp
inline Tensor make_tensor(DeviceBuffer<float>& buf,
                          std::initializer_list<int64_t> shape) {
  Tensor t = make_tensor(buf.data(), shape);
  TENSOR_CHECK((size_t)t.numel() <= buf.size(),
               "shape does not fit in the buffer");
  return t;
}
```

The rule that follows is simple: **a view must not outlive its buffer**. The type system does not enforce it, so the code keeps buffers in the scope that launches the work, and kernels only ever receive views.

<figure class="diagram" markdown="0">
<ol class="flow">
<li class="step-1"><strong>DeviceBuffer</strong><span>cudaMalloc in the constructor, owns the bytes</span></li>
<li class="step-2"><strong>make_tensor</strong><span>Checks the shape fits, sets row-major strides</span></li>
<li class="step-2"><strong>transpose / slice</strong><span>New views of the same memory, no copies</span></li>
<li class="step-3"><strong>Kernels</strong><span>Receive views by value and read or write</span></li>
<li class="step-3"><strong>Destructor</strong><span>cudaFree once, when the buffer leaves scope</span></li>
</ol>
<figcaption class="diagram-caption">One owner per allocation; any number of views in between.</figcaption>
</figure>

## Host and device copies

Two helpers move data across PCIe: `tensor_upload` and `tensor_download`. On the host side the data is always contiguous row-major. When the view is contiguous too, one `cudaMemcpy` is enough. When it is not, the helper stages the data in a temporary contiguous buffer and lets a kernel do the scatter or gather:

`src/kernels/tensor_ops.cu`

```cpp
void tensor_upload(Tensor dst, const float* host) {
  int64_t n = dst.numel();
  if (dst.is_contiguous()) {
    CUDA_CHECK(cudaMemcpy(dst.data, host, n * sizeof(float),
                          cudaMemcpyHostToDevice));
    return;
  }
  // Non-contiguous: stage contiguously, then scatter with the strided copy kernel.
  DeviceBuffer<float> staging(n);
  staging.upload(host);
  tensor_copy(dst, contiguous_like(dst, staging.data()));
  CUDA_CHECK(cudaDeviceSynchronize());  // wait before freeing staging
}
```

The explicit synchronization is there because the kernel launch is asynchronous, and the code does not rely on `cudaFree` waiting for it before `staging` is released. On the download side no extra call is needed, because the final `cudaMemcpy` to the host waits for earlier work on the default stream.

The fill and copy kernels behind these helpers use one thread per **logical** element. Each thread turns its linear index into a memory offset by peeling coordinates off from the last dimension:

`src/tensor.cuh`

```cpp
  __host__ __device__ int64_t offset_of(int64_t i) const {
    int64_t off = 0;
    for (int d = ndim - 1; d >= 0; --d) {
      off += (i % shape[d]) * strides[d];
      i /= shape[d];
    }
    return off;
  }
```

`src/kernels/tensor_ops.cu`

```cpp
__global__ void copy_kernel(Tensor dst, Tensor src, int64_t n) {
  int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst.data[dst.offset_of(i)] = src.data[src.offset_of(i)];
}
```

The `if (i < n)` guard is what makes sizes that are not a multiple of the 256-thread block safe: the last block has idle threads, and they must not write.

<div class="callout callout-tip" markdown="1">
**Performance note.** This kernel favors generality over speed: 64-bit division and modulo are expensive on a GPU, and a transposed source makes neighboring threads read far-apart addresses. That is fine for setup and tests. Hot paths in later days get specialized kernels, and the harness on Day 3 is how we will measure the difference on a real GPU.
</div>

## How it's tested

`tests/test_tensor.cu` compares the GPU helpers against a CPU reference in `ref/tensor_ref.hpp`. The reference walks views with four plain nested loops and hand-written strides, independent of the unravel logic in `offset_of`, so the two implementations check each other. Every comparison is exact (`atol = rtol = 0`) because these operations only move bits; there is no arithmetic to round.

| Test | **What it checks** | **Tolerance** |
| --- | --- | --- |
| **shape/ (5 cases)** | Strides and numel for 1D, 3D, 4D, size-1 dims, transpose and slice views | Exact integers |
| **transfer/round trip** | Upload then download of 3 × 37 × 11 = 1,221 floats (not a multiple of 256) | Exact |
| **fill/contiguous** | Every element equals the fill value | Exact |
| **view/transpose** | Download, copy and upload of a transposed (2, 3, 5, 7) tensor, plus a multi-block transpose of the 1,221-float tensor | Exact |
| **view/slice** | Download and fill of a slice; elements outside it stay untouched | Exact |

## Run it yourself

The pipeline that ships this series has no GPU: this code was **compiled and reviewed, but not yet run on a GPU**. Device code is compiled to PTX for sm_75 and sm_86 with clang and NVIDIA's headers. Running it is your part. In a fresh Colab or Kaggle notebook with a T4:

```bash
!git clone https://github.com/leoengufmg/cloud-data-blog.git
%cd cloud-data-blog/projects/minigpt-cuda
!cmake -B build && cmake --build build -j
!ctest --test-dir build --output-on-failure
!./build/test_tensor
```

`ctest` runs `test_smoke` and `test_tensor` and should report both as passed. Running `test_tensor` directly prints one line per case: shape checks print `PASS` or `FAIL`, data checks print `PASS` with `max_err=0.000e+00`, and the last line should read `ALL PASS`.

A failing data check names the first wrong index and the expected value. If you run it, I would like to hear what you got.

The full code is on GitHub: [`src/tensor.cuh`](https://github.com/leoengufmg/cloud-data-blog/blob/main/projects/minigpt-cuda/src/tensor.cuh), [`src/kernels/tensor_ops.cu`](https://github.com/leoengufmg/cloud-data-blog/blob/main/projects/minigpt-cuda/src/kernels/tensor_ops.cu) and [`tests/test_tensor.cu`](https://github.com/leoengufmg/cloud-data-blog/blob/main/projects/minigpt-cuda/tests/test_tensor.cu).

## Key takeaways

- `DeviceBuffer` **owns** GPU memory; `Tensor` is a cheap **view**.
- **Strides** turn coordinates into offsets: offset = coordinates · strides.
- **Row-major**: the last stride is 1, earlier ones multiply later sizes.
- `transpose` and `slice` change only metadata, with **no copies**.
- Non-contiguous transfers use a **staging buffer** and a copy kernel.
- Tests match an **independent CPU reference** exactly, on odd sizes.

## Next

Day 2 fills these tensors with something useful: random initialization on the GPU with a stateless, counter-based RNG for uniform and normal values, reproducible from a seed.
