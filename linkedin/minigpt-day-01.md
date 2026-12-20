I'm building a GPT from scratch in C++ and CUDA, in public, one feature a day. No PyTorch, no framework: every kernel written by hand, tested and explained.

Day 1 of minigpt.cu: tensors on the GPU.

→ Ownership and layout are different jobs: a DeviceBuffer owns GPU memory, a Tensor is just a view (pointer, shape, strides)
→ A stride is how many elements you skip per index step; in row-major order the last one is 1
→ Transpose and slice only change metadata, so they cost nothing but produce non-contiguous views
→ Copying a non-contiguous view to the host needs a staging buffer and a strided copy kernel
→ Tests compare against an independent CPU reference, exactly, on sizes that are not a multiple of the block size

The code is compiled and reviewed by an automated pipeline, but that pipeline has no GPU. If you have a free Colab T4, you can be the first to run the tests.

When you first met strides (NumPy, PyTorch, CUDA), what made them click for you?

https://leoengufmg.github.io/cloud-data-blog/minigpt-cuda/

#CUDA #GPU #LLM #OpenSource #CPlusPlus
