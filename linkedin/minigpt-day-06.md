Repeated tokens make GPU threads collide. Day 6 of minigpt.cu writes the first backward kernel, and it needs atomics.

I'm building a GPT from scratch in C++ and CUDA, in public, one feature a day. No PyTorch, no framework: every piece written by hand, tested and explained.

→ The backward of an embedding lookup is a scatter-add: each gradient row is added into the table row of its token
→ Two threads with the same token can both read, add and store, and one update silently disappears; atomicAdd prevents that
→ Atomics that hit the same address are applied one after another, so the cost depends on how often tokens repeat, not just on array sizes
→ Atomics fix correctness, not order: FP32 addition is not associative, so the last bits can change between runs
→ The position gradient needs no atomics: one thread owns each element and sums over the batch

The tests use values that sum exactly in any order, so they can demand bit-exact results despite atomic reordering. The code is compiled and reviewed by an automated pipeline with no GPU, so nothing has been run yet.

Do you need bit-identical training runs, or is run-to-run noise fine for you?

https://leoengufmg.github.io/cloud-data-blog/minigpt-cuda/

#CUDA #GPU #LLM #OpenSource #MachineLearning
