A transformer can't do math on token ids. Day 5 of minigpt.cu writes the first model kernel: the embedding lookup that turns ids into vectors.

I'm building a GPT from scratch in C++ and CUDA, in public, one feature a day. No PyTorch, no framework: every piece written by hand, tested and explained.

→ An embedding lookup is a row read from a (V, C) table, not a one-hot matrix multiply
→ One thread per output number, with a guard for the partial last block
→ Position vectors are added, not appended, so every layer keeps width C
→ Channels as the fastest index keep every warp's reads and writes coalesced; the bench times a strided mapping next to it
→ An out-of-range id becomes a NaN row instead of a silent out-of-bounds read

The code is compiled and reviewed by an automated pipeline that has no GPU, so nothing here has been run yet. If you have a free Colab T4, run bench_embedding and tell me how far apart the two mappings are.

How do you catch bad token ids in your training pipelines?

https://leoengufmg.github.io/cloud-data-blog/minigpt-cuda/

#CUDA #GPU #LLM #OpenSource #MachineLearning
