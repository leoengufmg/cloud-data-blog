One output per thread wastes most of a GPU's arithmetic. Day 10 of minigpt.cu gives every thread sixteen.

I'm building a GPT from scratch in C++ and CUDA, in public, one feature a day. No PyTorch, no framework: every piece written by hand, tested and explained.

Today: a register-tiled matrix multiply, selectable next to the naive and tiled kernels.

→ Each thread keeps a 4×4 block of outputs in registers, so every value read from shared memory feeds four multiply-adds instead of one
→ A 64×64 block tile doubles the reuse of global memory: 16 FLOPs per byte loaded, up from 8
→ Tiles load as one float4 per thread when sizes and pointers allow it, with a scalar fallback that the tests cover on purpose
→ Storing the a tile transposed with rows of 66 floats, not 64, removes a 4-way shared-memory bank conflict
→ An optional cuBLAS baseline, behind a CMake flag, shows how far a hand-written kernel still is from a tuned library

The code is compiled and reviewed by an automated pipeline with no GPU, so nothing has been run yet. Tomorrow: the matmul backward pass.

What share of cuBLAS would you expect a kernel like this to reach on a T4?

https://leoengufmg.github.io/cloud-data-blog/minigpt-cuda/

#CUDA #GPU #LLM #OpenSource #HPC
