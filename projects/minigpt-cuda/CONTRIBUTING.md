# How a feature is built

1. Take the next day from `_data/minigpt_roadmap.yml`. Its `acceptance` field is the definition of done.
2. Implement it under `projects/minigpt-cuda/` only: kernels in `src/kernels/`, CPU references in `ref/`, tests in `tests/test_<feature>.cu`, benchmarks in `bench/` when relevant.
3. Rules for code:
   - Kernels go in `src/kernels/<name>.cu` with declarations of their host launch functions in `src/kernels/<name>.cuh`; CMake builds all of them into the `minigpt` library that tests and benches link against.
   - Every kernel has a CPU reference and a test with sizes that are **not** multiples of the block size.
   - Check every CUDA call (`CUDA_CHECK`) and every launch (`CUDA_CHECK_LAUNCH`).
   - Tolerances are justified in a comment (dtype and reduction length).
   - No external dependencies beyond the CUDA toolkit (cuBLAS only behind an optional CMake flag).
   - Keep changes scoped to the feature; do not rewrite earlier features unless the acceptance asks for it.
4. `bash tools/cuda-check.sh` must print `OK` for every file.
5. Add a line to `CHANGELOG.md`: `- Day NN — <feature>`.
6. Never state benchmark numbers or test results that were not measured on a real GPU. The automated pipeline compiles and reviews code but cannot run it.
