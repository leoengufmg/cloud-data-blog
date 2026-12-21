A GPT starts life as millions of random numbers. Day 2 of minigpt.cu is about making them on the GPU, reproducibly.

I'm building a GPT from scratch in C++ and CUDA, in public, one feature a day. No PyTorch, no framework: every kernel written by hand, tested and explained.

→ Random init breaks the symmetry between neurons, and its std sets the scale of every activation (GPT-2 uses 0.02)
→ A counter-based RNG needs no per-thread state: the bits for element i are a pure function of (seed, i)
→ The top 24 random bits give an exact, unbiased float in [0, 1)
→ Box-Muller turns two uniforms into two normal samples, one thread per pair
→ Same seed, same values, whatever the grid size or tensor view; tests compare against a sequential CPU generator and check mean and std on 1M samples

The code is compiled and reviewed by an automated pipeline, but that pipeline has no GPU. If you have a free Colab T4, you can be the first to run the tests.

How do you seed your training runs: one global seed, or one per tensor?

https://leoengufmg.github.io/cloud-data-blog/minigpt-cuda/

#CUDA #GPU #LLM #OpenSource #DeepLearning
