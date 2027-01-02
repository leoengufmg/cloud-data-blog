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

## Running tests and benchmarks
Tests and benchmarks are separate executables. `ctest` runs every `tests/test_*.cu`; benchmarks in `bench/bench_*.cu` are built by the same `cmake --build` but never run by `ctest`.
```bash
cd projects/minigpt-cuda
cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
ctest --test-dir build --output-on-failure   # all tests
./build/test_init                            # one test, with its per-case output
./build/bench_smoke                          # the harness smoke benchmark
```
- **Tests** print one `PASS`/`FAIL` line per case (numeric comparisons also print the largest error seen), and exit non-zero on any failure. Every tolerance is justified in a comment next to the check.
- **Benchmarks** first check each kernel against its CPU reference (`check/...` lines) and refuse to time a kernel that fails. Then they print one row per kernel: median, min and max time over 21 runs after 5 warm-up runs, timed with CUDA events (`ref/bench.hpp`), plus effective GB/s and GFLOP/s computed from the median.
- Read **median** as the result; a max far above the median means noisy runs. Compare GB/s with the theoretical peak printed on the first line, and GFLOP/s with your GPU's FP32 peak from its datasheet.
- Run benchmarks on an otherwise idle GPU, and run them twice: numbers that change a lot between runs are not yet worth reporting.
- `bench_matmul_regtiled` can also time cuBLAS SGEMM as a baseline. It is off by default, so nothing beyond the CUDA runtime is needed; turn it on with `cmake -B build -DCMAKE_BUILD_TYPE=Release -DMINIGPT_WITH_CUBLAS=ON`.
- `bench_matmul_backward` times the matmul backward pass next to the forward pass, and each of its parts (two transposes, two matmuls, the bias column sum), at the GPT-2 small layer shapes.
- `bench_gelu` times GELU forward and backward, plain and with the fused bias, at GPT-2 small's MLP activation size (8 x 1024 tokens x 3072 features). Read GB/s: GELU is limited by memory bandwidth.
- `bench_layernorm` times the LayerNorm forward pass at 8,192 rows and the widths of GPT-2 small, medium and XL (768, 1,024 and 1,600). Read GB/s: LayerNorm is limited by memory bandwidth.

## Prepare a dataset
Any UTF-8 text file can be turned into training data with the character-level tokenizer (Python 3, standard library only):
```bash
cd projects/minigpt-cuda
python3 tools/prepare_data.py --self-test             # checks the script on a synthetic corpus
python3 tools/prepare_data.py input.txt --out-dir data
```
It writes `data/train.bin` and `data/val.bin` (token ids as raw uint16 little-endian; the last 10% of the text is validation) and `data/meta.json` (the vocabulary, `itos`, and token counts). `src/data.hpp` loads a `.bin` file and samples random (B, T) batches of inputs and next-token targets.

## Compile check without a GPU
```bash
bash projects/minigpt-cuda/tools/cuda-check.sh
```
Uses clang++ with NVIDIA's official CUDA headers from PyPI to compile every `.cu` file (device code to PTX for sm_75 and sm_86). It proves the code compiles; it does not run it.

## Status
Features are compile-checked and reviewed on every merge. Tests are written to run on a GPU; results measured on real hardware are reported in the articles only when they were actually measured.

## License
MIT
