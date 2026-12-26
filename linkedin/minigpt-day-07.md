Not every GPU kernel in a GPT is a matrix multiply. Day 7 of minigpt.cu writes the small ones that run everywhere: add, scale and residual add.

I'm building a GPT from scratch in C++ and CUDA, in public, one feature a day. No PyTorch, no framework: every piece written by hand, tested and explained.

→ An add does one FLOP per 12 bytes moved, so these kernels are limited by memory bandwidth, not arithmetic
→ A grid-stride loop launches a fixed grid sized from the GPU's SM count and lets each thread walk the array, so any size works
→ float4 loads move 16 bytes per instruction: a quarter of the load and store instructions, with a scalar tail for the last n % 4 elements
→ float4 needs 16-byte aligned addresses; a pointer 1 float into a buffer is not, so the library falls back to the scalar path
→ Each output is one rounded FP32 operation, so the tests demand bit-exact results on both paths

The code is compiled and reviewed by an automated pipeline with no GPU, so nothing has been run yet.

Have you seen float4 make a real difference in a memory-bound kernel, or was the gain small?

https://leoengufmg.github.io/cloud-data-blog/minigpt-cuda/

#CUDA #GPU #LLM #OpenSource #HPC
