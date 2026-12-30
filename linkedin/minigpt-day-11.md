A forward pass predicts. A backward pass is what lets a model learn. Day 11 of minigpt.cu adds the first one.

I'm building a GPT from scratch in C++ and CUDA, in public, one feature a day. No PyTorch, no framework: every piece written by hand, tested and explained.

Today: the backward pass of the matrix multiply, the gradient behind every linear layer.

→ dA = dC · Bᵀ and dB = Aᵀ · dC fall out of the chain rule, and the shapes leave only one way to write them
→ Instead of new kernels, the backward pass transposes into a scratch buffer and reuses the three forward kernels from earlier days
→ A shared-memory transpose with 33-float tile rows keeps reads and writes coalesced and avoids a 32-way bank conflict
→ The bias gradient is a column sum, done without atomics so results are reproducible bit for bit
→ A finite-difference test checks every gradient against the forward pass itself, with no formula involved

The code is compiled and reviewed by an automated pipeline with no GPU, so nothing has been run yet. Tomorrow: GELU, forward and backward.

How do you check your gradients: finite differences, a reference framework, or both?

https://leoengufmg.github.io/cloud-data-blog/minigpt-cuda/

#CUDA #GPU #LLM #OpenSource #DeepLearning
