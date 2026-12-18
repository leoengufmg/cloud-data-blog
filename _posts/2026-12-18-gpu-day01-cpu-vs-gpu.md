---
layout: post
title: "CPU vs GPU: why LLM training runs on GPUs"
description: "How GPUs trade per-thread speed for massive throughput, how SMs, warps and the memory system work, and how to get a free GPU to start practicing."
date: 2026-12-18 07:00:00 -0300
lang: en
categories: [en]
series: gpu-llm
series_day: 1
domains: [GPU foundations]
tags: [gpu, cuda, llm]
---

Training a large language model is, at its core, an enormous number of multiply-adds on big matrices. A CPU can do that work, but it was designed to run a few threads as fast as possible, and that's the wrong goal for this job. A GPU makes the opposite bet: it runs tens of thousands of slow, simple threads at once and wins on total throughput. This article explains that trade-off, the hardware that makes it work, and how to get a free GPU so you can run your first kernel tomorrow.

<!--more-->

## Latency vs throughput

Two numbers describe any processor's performance. **Latency** is how long one task takes from start to finish. **Throughput** is how many tasks finish per second. A CPU is optimized for latency; a GPU is optimized for throughput.

A useful picture: a CPU is a sports car, a GPU is a fleet of buses. The car gets one person across town fastest. The buses move ten thousand people per hour, even though each bus is slower and stops often.

| Design choice | **CPU** | **GPU** |
| --- | --- | --- |
| Cores | Tens of powerful cores | Thousands of simple lanes |
| Goal | Finish each thread quickly | Finish the most work per second |
| Chip area spent on | Caches, branch prediction, out-of-order logic | Arithmetic units and registers |
| Hiding memory latency | Large caches and speculation | Switching to other threads that are ready |
| Best workload | Branchy, sequential, varied logic | The same operation on huge arrays |

The key insight is in the fourth row. Reading from main memory takes hundreds of clock cycles on either processor. A CPU fights this with big caches and by guessing what comes next. A GPU simply keeps so many threads in flight that while some wait for memory, others are ready to compute. It **hides latency with parallelism** instead of avoiding it.

<div class="callout callout-key" markdown="1">
**Key idea.** A GPU is fast only when you give it enough independent work. A kernel with a few hundred threads leaves most of the chip idle; LLM workloads, with millions of independent multiply-adds per layer, are a natural fit.
</div>

This also explains why data engineers already have good intuition for GPUs. A distributed job on a cluster is slow per record but fast in aggregate, works best when records are independent, and is often limited by moving data rather than by computing on it. Every one of those statements is true of a GPU.

## SMs, warps and SIMT

An NVIDIA GPU is built from repeated blocks called **streaming multiprocessors (SMs)**. Each SM has its own arithmetic units, a large register file, a scheduler and a small fast on-chip memory. A data-center GPU has on the order of a hundred SMs; the T4 you can use for free on Colab has 40.

When you launch a kernel, you launch a **grid** of thread **blocks**. Each block is assigned to one SM and stays there until it finishes. Inside the SM, threads are grouped into **warps of 32 threads**, and the warp is the real unit of execution.

<figure class="diagram" markdown="0">
<ol class="flow">
<li class="step-1"><strong>Grid</strong><span>Every thread of one kernel launch</span></li>
<li class="step-2"><strong>Block</strong><span>Up to 1,024 threads, runs on one SM</span></li>
<li class="step-3"><strong>Warp</strong><span>32 threads issued together</span></li>
<li class="step-3"><strong>Thread</strong><span>One index, its own registers</span></li>
</ol>
<figcaption class="diagram-caption">Software groups threads into blocks; the hardware runs each block as warps of 32.</figcaption>
</figure>

NVIDIA calls this model **SIMT: single instruction, multiple threads**. All 32 threads of a warp execute the same instruction at the same time, each on its own data. You write code for one thread, using its index to pick which element it works on, and the hardware runs it 32 lanes at a time.

| Concept | **What you write** | **What the hardware does** |
| --- | --- | --- |
| Thread | Code for one element | One lane of a warp |
| Block | A group that can share memory and synchronize | Placed on one SM |
| Warp | Not written explicitly | 32 lanes issued together |
| Grid | The whole problem | Spread across all SMs |

Two consequences matter from day one. First, if threads in the same warp take different branches of an `if`, the warp runs both paths one after the other with some lanes switched off. This is **warp divergence**, and Day 5 measures its cost.

Second, each SM can keep many warps resident at once, up to dozens, and its scheduler picks a ready warp every cycle. That fast switching is how the latency hiding from the previous section actually happens.

<div class="callout callout-tip" markdown="1">
**Interview tip.** If asked "what is a warp?", give the number and the consequence: 32 threads that execute in lockstep, so divergent branches serialize and memory accesses from those 32 threads should be contiguous.
</div>

## The GPU memory system at a glance

Compute is rarely the bottleneck on a GPU; moving data is. The memory system is a hierarchy that trades size for speed, and almost every optimization in this series is about keeping data in the faster levels.

| Level | **Scope** | **Size, order of magnitude** | **Relative speed** |
| --- | --- | --- | --- |
| **Registers** | One thread | Tens of thousands of 32-bit registers per SM | Fastest |
| **Shared memory / L1** | One block, on the SM | Tens of KB per SM | Very fast, on-chip |
| **L2 cache** | Whole GPU | A few MB to tens of MB | Fast, on-chip |
| **Global memory (HBM or GDDR)** | Whole GPU | 16 to 80+ GB | Hundreds of cycles away |
| **Host memory over PCIe/NVLink** | CPU side | Hundreds of GB | Slowest from the GPU's view |

Exact sizes vary by GPU generation, so check NVIDIA's documentation for the card you use. The shape of the hierarchy is what stays constant.

**Registers** hold each thread's local variables. **Shared memory** is a scratchpad that you manage explicitly: threads in a block load a tile of data into it once and then reuse it many times. This one idea makes tiled matrix multiply several times faster than the naive version, which you'll build on Day 11.

**Global memory** is the big pool where tensors live; its bandwidth is high in absolute terms, hundreds of GB/s on a T4 and a few TB/s on recent data-center GPUs, but compared with how fast the SMs can compute, it is always the scarce resource.

<div class="callout callout-trap" markdown="1">
**Common trap.** Copying data between CPU and GPU inside a training loop. The PCIe link is far slower than GPU memory, so production code keeps tensors on the GPU and transfers as little as possible.
</div>

The ratio between compute and memory bandwidth decides whether a kernel is **compute-bound** or **memory-bound**. Matrix multiply reuses each value many times, so it can keep the arithmetic units busy. Element-wise operations like adding two vectors read and write every value once and are limited by bandwidth. Day 7 turns this into the roofline model.

## Setting up a free GPU on Colab or Kaggle

You don't need to own an NVIDIA GPU to follow this series. Google Colab and Kaggle Notebooks both offer free GPU sessions, usually with an NVIDIA T4, under usage limits that change over time. Check each service's current terms.

<figure class="diagram" markdown="0">
<ol class="flow">
<li class="stage--foundations"><strong>Open a notebook</strong><span>Colab or Kaggle, signed in</span></li>
<li class="stage--ingest"><strong>Enable the GPU</strong><span>Change runtime type or accelerator</span></li>
<li class="stage--storage"><strong>Check the device</strong><span>Run nvidia-smi in a cell</span></li>
<li class="stage--exam"><strong>Build the lab</strong><span>Clone, cmake, run</span></li>
</ol>
<figcaption class="diagram-caption">Four steps from a blank notebook to running your own CUDA code.</figcaption>
</figure>

In Colab, choose **Runtime → Change runtime type → T4 GPU**. In Kaggle, open the notebook settings and choose a GPU accelerator. Then, in a notebook cell:

```bash
!nvidia-smi                      # GPU model, memory, driver and CUDA version
!nvcc --version                  # the CUDA compiler is preinstalled
!git clone https://github.com/leoengufmg/cloud-data-blog.git
%cd cloud-data-blog/labs/gpu-llm
!cmake -B build && cmake --build build -j
!./build/00_device_info
```

The `!` runs a shell command and `%cd` changes the notebook's working directory. Sessions are temporary, so commit your work to Git before the runtime disconnects.

The first program prints the numbers this article talked about, read directly from the hardware:

```cpp
#include <cstdio>
#include <cuda_runtime.h>

int main() {
  cudaDeviceProp p;
  cudaGetDeviceProperties(&p, 0);  // device 0 = first GPU
  printf("GPU: %s (compute capability %d.%d)\n", p.name, p.major, p.minor);
  printf("SMs: %d, warp size: %d\n", p.multiProcessorCount, p.warpSize);
  printf("Max threads per block: %d\n", p.maxThreadsPerBlock);
  printf("Registers per SM: %d\n", p.regsPerMultiprocessor);
  printf("Shared memory per SM: %zu KB\n",
         p.sharedMemPerMultiprocessor / 1024);
  printf("L2 cache: %d KB\n", p.l2CacheSize / 1024);
  printf("Global memory: %.1f GB\n", p.totalGlobalMem / 1e9);
}
```

## End-to-end example: training compute

A common rule of thumb estimates the compute for training a transformer as about **6 × parameters × training tokens** floating-point operations: two for each multiply-add in the forward pass and roughly twice that again for the backward pass. Take a model with 7 billion parameters trained on 1 trillion tokens:

6 × 7×10⁹ × 10¹² ≈ **4.2×10²² operations**.

Now compare how long that takes at different sustained speeds. The speeds below are round assumptions for illustration, not benchmarks of specific chips.

| Hardware (assumed sustained speed) | **Time for 4.2×10²² operations** |
| --- | --- |
| **One server CPU** at 2 TFLOP/s | About 670 years |
| **One data-center GPU** at 400 TFLOP/s | About 3.3 years |
| **1,000 GPUs** at 400 TFLOP/s each | About 29 hours, before communication overhead |

The table shows two things. First, the gap between CPU and GPU is not a percentage; it's orders of magnitude, because matrix multiply maps perfectly onto thousands of lanes and specialized Tensor Cores.

Second, even one GPU isn't enough, which is why training is spread across many GPUs, and why every percent of kernel efficiency matters: on a run that size, a kernel that is 10% faster saves real money.

Here is where time goes inside one training step, and where this series focuses:

<figure class="diagram" markdown="0">
<div class="arch">
<div class="arch-col">
<p class="arch-head">Data</p>
<span class="arch-box">Token batches</span>
<span class="arch-box">Host to GPU copy</span>
</div>
<div class="arch-col stage--ingest">
<p class="arch-head">Forward pass</p>
<span class="arch-box">GEMMs (Days 10–12)</span>
<span class="arch-box">Softmax, attention (15–20)</span>
<span class="arch-box">Norms, activations (17)</span>
</div>
<div class="arch-col stage--storage">
<p class="arch-head">Backward pass</p>
<span class="arch-box">Gradient GEMMs</span>
<span class="arch-box">Fused backward kernels (21)</span>
</div>
<div class="arch-col stage--exam">
<p class="arch-head">Update</p>
<span class="arch-box">Optimizer step</span>
<span class="arch-box">Gradient sync across GPUs</span>
</div>
</div>
<figcaption class="diagram-caption">Matrix multiplies dominate the forward and backward passes; the rest is mostly memory-bound kernels.</figcaption>
</figure>

## Lab

Today's lab is a spec sheet for the GPU you'll use all month. Open [`labs/gpu-llm/cuda/00_device_info.cu`](https://github.com/leoengufmg/cloud-data-blog/blob/main/labs/gpu-llm/cuda/00_device_info.cu), build it in Colab or Kaggle as shown above, and run it next to `nvidia-smi`.

| Step | **What to do** | **What to record** |
| --- | --- | --- |
| 1 | Run `nvidia-smi` | GPU model, memory, driver and CUDA versions |
| 2 | Run `./build/00_device_info` | SMs, registers, shared memory, L2 |
| 3 | Look up the GPU's datasheet | Peak memory bandwidth and FP32/FP16 throughput |
| 4 | Compute peak FLOP/s ÷ bandwidth | Operations needed per byte to stay compute-bound |

On a T4, expect 40 SMs, a warp size of 32 and a maximum of 1,024 threads per block. Save the results in `labs/gpu-llm/notes/diario.md`; step 4 becomes the starting point of the roofline analysis on Day 7.

<div class="callout callout-key" markdown="1">
**Key idea.** Keep this spec sheet open all month. Every result you measure, in GB/s or GFLOP/s, means something only when compared with these peaks.
</div>

## How this comes up in interviews

GPU interviews often open with architecture before any code. Strong answers connect each hardware fact to a consequence for code and use numbers from a GPU you have measured yourself.

| Topic | **Key fact** | **Consequence for code** |
| --- | --- | --- |
| **Why GPUs for deep learning** | Throughput over latency | Give the GPU enough independent work |
| **Warps** | 32 threads in lockstep | Avoid divergence; neighbors read neighboring addresses |
| **Memory hierarchy** | Global memory is far | Reuse data in shared memory and registers |
| **Host transfers** | PCIe is the slowest link | Keep tensors on the GPU |

## Key takeaways

- CPUs optimize **latency**; GPUs optimize **throughput** and hide memory latency by keeping many threads in flight.
- A GPU is made of **SMs**; blocks run on one SM, and threads execute in **warps of 32** under the SIMT model.
- **Moving data costs more than computing on it**: registers and shared memory are fast, global memory is far, PCIe is farther.
- LLM training is dominated by **matrix multiplies**, which fit GPUs so well that the CPU gap is orders of magnitude.
- You can practice with a **free T4** on Colab or Kaggle; measure its specs before optimizing anything.

## Tomorrow

Day 2 covers the C++ you need on the host side of GPU code: ownership, RAII for device memory, templates and error handling, ending with a `DeviceBuffer<T>` class you'll use in every lab after.
