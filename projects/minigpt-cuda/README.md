# minigpt.cu

A small GPT language model trained **from scratch in C++ and CUDA**, with no deep learning framework. Every kernel (embeddings, matrix multiply, LayerNorm, attention, softmax cross-entropy, AdamW) is written by hand, tested against a CPU reference and explained in an article.

The project grows **one feature a day**. Each feature arrives as a pull request with code, tests and a blog post, and is merged only after automated reviews.

- Roadmap (source of truth): [`_data/minigpt_roadmap.yml`](../../_data/minigpt_roadmap.yml)
- Build log on the blog: https://leoengufmg.github.io/cloud-data-blog/minigpt-cuda/
- Changes: [CHANGELOG.md](CHANGELOG.md) · How features are built and reviewed: [CONTRIBUTING.md](CONTRIBUTING.md)

## Layout
```
src/            # headers and CUDA kernels (src/kernels/*.cu)
ref/            # CPU reference implementations and test helpers
tests/          # tests/test_*.cu  -> one CTest test each
bench/          # bench/bench_*.cu -> benchmark executables
tools/          # cuda-check.sh (compile check without a GPU), data prep
```

## Build and test (needs an NVIDIA GPU; a free T4 on Colab or Kaggle works)
```bash
cd projects/minigpt-cuda
cmake -B build && cmake --build build -j
ctest --test-dir build --output-on-failure
```

## Compile check without a GPU
```bash
bash projects/minigpt-cuda/tools/cuda-check.sh
```
Uses clang++ with NVIDIA's official CUDA headers from PyPI to compile every `.cu` file (device code to PTX for sm_75 and sm_86). It proves the code compiles; it does not run it.

## Status
Features are compile-checked and reviewed on every merge. Tests are written to run on a GPU; results measured on real hardware are reported in the articles only when they were actually measured.

## License
MIT
