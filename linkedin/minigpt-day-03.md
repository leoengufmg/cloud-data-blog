Before making a kernel fast, you need a way to prove it is right and to measure "fast" honestly. Day 3 of minigpt.cu builds that harness.

I'm building a GPT from scratch in C++ and CUDA, in public, one feature a day. No PyTorch, no framework: every kernel written by hand, tested and explained.

→ Every benchmark checks the kernel against a plain CPU loop first, and refuses to time a wrong result
→ A tolerance is a small error analysis: a copy must be exact, a fused multiply-add may differ by an ulp
→ Kernel launches are asynchronous, so host clocks lie: time with CUDA events, after warm-up, and report the median of 21 runs
→ Report GB/s or GFLOP/s depending on arithmetic intensity: a T4 needs about 25 FLOPs per byte before compute, not memory, becomes the limit

The code is compiled and reviewed by an automated pipeline, but that pipeline has no GPU. If you have a free Colab T4, run bench_smoke and tell me what fraction of peak bandwidth your copy reaches.

How do you decide a tolerance in your GPU tests: rule of thumb, or error analysis?

https://leoengufmg.github.io/cloud-data-blog/minigpt-cuda/

#CUDA #GPU #LLM #OpenSource #HPC
