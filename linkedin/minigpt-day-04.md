A GPT never reads text. It reads integers and learns to predict the next one. Day 4 of minigpt.cu builds the pipeline that makes those integers.

I'm building a GPT from scratch in C++ and CUDA, in public, one feature a day. No PyTorch, no framework: every piece written by hand, tested and explained.

→ Character-level tokenization: one id per character, from a sorted vocabulary so the same text always gets the same ids
→ The validation set is one contiguous stretch at the end of the corpus, so no training window overlaps it
→ Token files are raw uint16, little-endian, no header: two bytes per token and trivial to read from C++
→ One window of T + 1 tokens gives T training examples: the target is the input shifted by one
→ Batches come from seeded, unbiased random offsets, so two runs see exactly the same data

The C++ is compiled and reviewed by an automated pipeline that has no GPU. The Python data script needs no GPU, and its self-test ran. If you have a free Colab T4, run test_data and tell me what you see.

Did you start your first language model with characters or with BPE, and would you choose the same again?

https://leoengufmg.github.io/cloud-data-blog/minigpt-cuda/

#CUDA #GPU #LLM #OpenSource #MachineLearning
