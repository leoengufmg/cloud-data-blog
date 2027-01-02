Compute a variance as E[x²] − E[x]² in FP32, on 768 values near 1000, and you can get a negative number. Day 13 of minigpt.cu is about not doing that.

I'm building a GPT from scratch in C++ and CUDA, in public, one feature a day. No PyTorch, no framework: every piece written by hand, tested and explained.

Today: the LayerNorm forward pass, which normalizes every token's activations before attention and before the MLP.

→ Two passes over each row: the mean first, then the variance around it. In a CPU FP32 experiment, the one-pass shortcut gave −0.375 for a true variance of 0.326
→ One warp per row: 32 lanes read 32 consecutive floats per step, with no shared memory
→ A butterfly of __shfl_xor_sync adds 32 partial sums in 5 steps and leaves the total in every lane
→ The row loop keeps whole warps together, so the full shuffle mask is always valid
→ Mean and rstd are saved per row (64 KB for GPT-2 small) so the backward pass skips two reductions

The code is compiled and reviewed by an automated pipeline with no GPU, so nothing has been run on one yet. Tomorrow: LayerNorm backward.

Where have you been bitten by a one-pass variance?

https://leoengufmg.github.io/cloud-data-blog/minigpt-cuda/

#CUDA #GPU #LLM #OpenSource #DeepLearning #NumericalComputing
