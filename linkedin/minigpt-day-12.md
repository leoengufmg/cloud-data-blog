Two matrix multiplies in a row are still one matrix multiply. The activation between them is what makes a deep network deep. Day 12 of minigpt.cu adds it.

I'm building a GPT from scratch in C++ and CUDA, in public, one feature a day. No PyTorch, no framework: every piece written by hand, tested and explained.

Today: GELU, the activation in every GPT-2 MLP, forward and backward.

→ GELU is a smooth ReLU: negative inputs keep a small gradient instead of a hard zero
→ GPT-2 uses a tanh approximation, within about 5e-4 of the exact function
→ Its textbook form computes 1 + tanh(u), which cancels for negative inputs in FP32; the identity 1 + tanh(u) = 2 / (1 + e^(−2u)) avoids that
→ The backward pass is s + 2·x·u′·s·(1 − s), with a guard so huge inputs give 1 or 0 instead of NaN
→ Fusing the bias add into the same kernel halves the memory traffic of the forward pass

The code is compiled and reviewed by an automated pipeline with no GPU, so nothing has been run yet. Tomorrow: LayerNorm with warp reductions.

Have you ever been bitten by catastrophic cancellation in an activation or a loss?

https://leoengufmg.github.io/cloud-data-blog/minigpt-cuda/

#CUDA #GPU #LLM #OpenSource #DeepLearning #NumericalComputing
