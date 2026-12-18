# GPU Programming for LLM Training — lab

Código práctico del track [GPU Programming for LLM Training in 30 days](https://leoengufmg.github.io/cloud-data-blog/gpu-llm-30-days/): **CUDA**, **WebGPU/WGSL**, **GLSL** y **C++** en el host, más diseño de tareas de evaluación para modelos.

Plan día a día: [PLAN.md](PLAN.md). Preguntas de entrevista: [notes/INTERVIEW.md](notes/INTERVIEW.md).

## Estructura
```
common/check.cuh        # CUDA_CHECK, GpuTimer, allclose
cuda/01_vector_add.cu   # completo (referencia)
cuda/02_reduction.cu    # atomic (dado) → shared → warp shuffle (TODO)
cuda/03_matmul.cu       # naive (dado) → tiled (TODO) → register tiling
cuda/04_softmax.cu      # naive (dado) → por bloque → online (TODO)
webgpu/                 # GEMM en WGSL + página de prueba
glsl/matmul.comp        # GEMM como compute shader Vulkan
tasks/                  # plantillas de tareas tipo "entrenamiento de LLM"
notes/                  # diario, profiling, entrevista
```

## Compilar (Colab/Kaggle con T4 o tu GPU NVIDIA)
```bash
cd labs/gpu-llm
cmake -B build && cmake --build build -j
./build/01_vector_add
```

## WebGPU
```bash
cd labs/gpu-llm && python -m http.server 8000   # abrir http://localhost:8000/webgpu/ en Chrome
```

## Resultados (completar a medida que avanzas)
| Kernel | Versión | Tiempo | GB/s o GFLOP/s |
|---|---|---|---|
| vector_add | v1 | | |
| reduction | atomic / shared / warp | | |
| matmul 1024³ | naive / tiled / cuBLAS | | |
| softmax 4096×1024 | naive / block / online | | |
