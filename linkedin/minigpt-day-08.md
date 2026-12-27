Most of the arithmetic in a GPT is one operation: a matrix multiply. Day 8 of minigpt.cu writes the first one, the naive way.

I'm building a GPT from scratch in C++ and CUDA, in public, one feature a day. No PyTorch, no framework: every piece written by hand, tested and explained.

→ Every linear layer is a matmul with one row per token: about 116 GFLOP per GPT-2 small block for 8 sequences of 1,024 tokens
→ One thread per output, with columns on threadIdx.x: reads of b and writes of out are coalesced, and a warp shares each read of a
→ A matmul costs 2·M·K·N FLOPs, and at the qkv shape it needs about 269 FLOPs per compulsory byte: compute-bound by nature
→ The naive kernel requests about 0.5 FLOP per byte, because every thread re-reads data that other threads already loaded
→ The tests use an FP32 error bound that grows with K, plus bit-exact cases with integer inputs

The code is compiled and reviewed by an automated pipeline with no GPU, so nothing has been run yet. Tomorrow: tiling with shared memory.

What fraction of FP32 peak would you expect a naive matmul to reach on a T4?

https://leoengufmg.github.io/cloud-data-blog/minigpt-cuda/

#CUDA #GPU #LLM #OpenSource #HPC
