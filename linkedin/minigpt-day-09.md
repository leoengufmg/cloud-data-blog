A matmul needs every value of its inputs many times. Day 9 of minigpt.cu stops fetching them again for every thread.

I'm building a GPT from scratch in C++ and CUDA, in public, one feature a day. No PyTorch, no framework: every piece written by hand, tested and explained.

Today: a tiled matrix multiply with shared memory, selectable next to yesterday's naive kernel.

→ Each block copies a 32×32 tile of a and of b into shared memory once, and 32 threads read every value from there
→ Global traffic goes from about 0.5 to 8 FLOPs per byte requested
→ Two __syncthreads per step, and every thread must reach both: no early return, even for threads outside the matrix
→ Partial tiles are filled with zeros, so shapes like 33×33×33 run the same loop and the extra terms are exact zeros
→ A warp reads along tile rows, so shared memory has no bank conflicts; column reads would need a padding column

The code is compiled and reviewed by an automated pipeline with no GPU, so nothing has been run yet. Tomorrow: several outputs per thread, held in registers.

How much faster than the naive kernel would you expect this to be on a T4?

https://leoengufmg.github.io/cloud-data-blog/minigpt-cuda/

#CUDA #GPU #LLM #OpenSource #HPC
