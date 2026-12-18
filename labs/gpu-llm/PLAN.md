# Plan de 30 días — GPU Programming Software Engineer (LLMs)

**Objetivo:** llegar a la entrevista pudiendo *explicar* y *demostrar* con código: arquitectura GPU, CUDA optimizado, WebGPU/WGSL, GLSL, host en C++, y cómo **diseñar tareas de programación GPU para entrenar/evaluar LLMs** (esto último es el núcleo real del puesto).

**Ritmo:** ~2 h/día (45 min teoría + 75 min práctica). Domingos: repaso + commit + post corto en LinkedIn.

**Sin GPU NVIDIA en casa:** usa Google Colab o Kaggle (T4 gratis). En una celda: `!git clone <tu repo> && cd gpu-llm-kernels-30d && cmake -B build && cmake --build build -j && ./build/01_vector_add`. Para WebGPU basta Chrome en tu PC.

**Regla de oro de cada día:** termina con un commit y 3 líneas en `notes/diario.md`: qué aprendí, qué medí, qué no entiendo aún.

---

## Semana 1 — Fundamentos: arquitectura GPU, C++ y CUDA básico

| Día | Teoría | Práctica | Entregable |
|---|---|---|---|
| 1 | CPU vs GPU: latencia vs throughput, SIMT, SMs, warps de 32 hilos | Abrir Colab con GPU, `nvidia-smi`, `deviceQuery` | Tabla con specs de la T4 (SMs, memoria, ancho de banda) |
| 2 | C++ moderno para host: punteros, RAII, `std::vector`, templates, lambdas | Mini-ejercicios C++ (clase `DeviceBuffer<T>` con RAII sobre `cudaMalloc/cudaFree`) | `common/device_buffer.hpp` |
| 3 | Modelo CUDA: grid/block/thread, `__global__`, índice global | Leer y ejecutar `cuda/01_vector_add.cu`; cambiar tamaños de bloque (64→1024) | Gráfico tiempo vs block size |
| 4 | Jerarquía de memoria: registros, shared, L1/L2, global; coalescing | Kernel que copia con acceso coalescido vs con stride; medir GB/s | `cuda/05_coalescing.cu` |
| 5 | Ejecución: warp divergence, occupancy, latencia oculta | Kernel con `if (threadIdx.x % 2)` vs sin divergencia | Nota explicando la diferencia medida |
| 6 | Errores y depuración: `cudaGetLastError`, `compute-sanitizer` | Provocar un out-of-bounds y detectarlo con `compute-sanitizer` | Captura en `notes/` |
| 7 | **Repaso** + modelo Roofline (intensidad aritmética) | Calcular intensidad de vector_add y matmul | Post: "Por qué vector_add está limitado por memoria" |

## Semana 2 — Optimización y profiling (lo que más preguntan)

| Día | Teoría | Práctica | Entregable |
|---|---|---|---|
| 8 | Reducciones paralelas, `__syncthreads()`, race conditions | `02_reduction.cu` → implementar `reduce_shared` | v2 correcta |
| 9 | Primitivas de warp: `__shfl_down_sync`, cooperative groups | Implementar `reduce_warp` | Tabla atomic vs shared vs warp |
| 10 | GEMM: por qué domina el entrenamiento de LLMs (FLOPs de un transformer) | Ejecutar `matmul_naive`, medir GFLOP/s | Baseline |
| 11 | Tiling en shared memory, bank conflicts | Implementar `matmul_tiled` | ≥3× sobre naive |
| 12 | Register tiling, vectorized loads (`float4`), comparación con cuBLAS | Stretch: 4×4 por hilo; llamar `cublasSgemm` como techo | Gráfico naive/tiled/cuBLAS |
| 13 | Nsight Systems vs Nsight Compute: qué mirar (SOL, occupancy, stalls) | Perfilar `matmul_tiled` con `ncu --set full` | `notes/profiling_matmul.md` |
| 14 | **Repaso** + streams y overlap copia/cómputo, pinned memory | 2 streams con `cudaMemcpyAsync` | Post: "De 200 a 1500 GFLOP/s" |

## Semana 3 — Kernels de LLM

| Día | Teoría | Práctica | Entregable |
|---|---|---|---|
| 15 | Softmax estable, atención `softmax(QKᵀ/√d)V` | `04_softmax.cu` → `softmax_block` | v2 correcta |
| 16 | Online softmax (Milakov & Gimelshein) | Implementar versión de 1 pasada | Explicación de la fórmula en `notes/` |
| 17 | LayerNorm/RMSNorm, fusión de kernels (menos tráfico a memoria) | Kernel RMSNorm fusionado + escala | `cuda/06_rmsnorm.cu` |
| 18 | Precisión mixta: FP16/BF16/FP8, `__half`, acumulación en FP32, loss scaling | Portar GEMM tiled a `__half` con acumulador float | Comparar error y velocidad |
| 19 | Tensor Cores y WMMA/MMA; idea de CUTLASS y Triton | Ejemplo WMMA 16×16×16 | `cuda/07_wmma.cu` |
| 20 | FlashAttention: tiling de Q/K/V + online softmax, por qué ahorra memoria | Versión simplificada (1 cabeza, d=64, FP32) | `cuda/08_flash_attn_lite.cu` |
| 21 | **Repaso** + backward de softmax/matmul (gradientes) | Verificar gradiente numérico vs analítico | Post: "FlashAttention explicado en 5 dibujos" |

## Semana 4 — WebGPU, GLSL, C++ host y diseño de tareas

| Día | Teoría | Práctica | Entregable |
|---|---|---|---|
| 22 | WebGPU: adapter/device, buffers, bind groups, pipelines; WGSL | Correr `webgpu/index.html` | Captura del resultado |
| 23 | `var<workgroup>`, `workgroupBarrier()`; equivalencias CUDA↔WGSL | GEMM tiled en WGSL | `webgpu/matmul_tiled.wgsl` |
| 24 | GLSL compute (Vulkan/OpenGL), `shared`, `barrier()`, SPIR-V | Validar `glsl/matmul.comp` y escribir versión tiled | Tabla CUDA vs WGSL vs GLSL |
| 25 | Integración host C++: extensión PyTorch (`torch.utils.cpp_extension`), pybind11 | Exponer tu softmax CUDA a PyTorch y comparar con `torch.softmax` | `torch_ext/` |
| 26 | **Diseño de tareas para LLMs**: enunciado, solución de referencia, grader, casos adversariales | Completar `tasks/001-fused-softmax` (reference + test) | Tarea 001 terminada |
| 27 | Rúbricas y evaluación: correctitud vs rendimiento, tolerancias numéricas, evitar ambigüedad | Crear tareas 002 (reducción con trampas) y 003 (WGSL) con `TASK_TEMPLATE.md` | 2 tareas nuevas |
| 28 | Revisar código de otros: detectar bugs (races, bank conflicts, sincronización) | Escribir 3 kernels con bugs ocultos y su explicación | `tasks/bug_hunt/` |

## Días 29–30 — Cierre y entrevista

| Día | Qué hacer |
|---|---|
| 29 | Pulir README con resultados (tablas y gráficos), limpiar código, hacer público el repo. Preparar tu "historia": Data Engineer → GPU (pipelines, rendimiento, escala). |
| 30 | Simulacro: responde en voz alta `notes/INTERVIEW.md` (30 min), live-coding de reducción y tiled matmul en 20 min cada uno sin mirar. |

---

### Cómo contar tu perfil en la entrevista
Vienes de Data Engineering (Python, SQL, Databricks): ya piensas en **throughput, particionado y cuellos de botella de I/O**. Puente: "una GPU es un cluster en un chip: los bloques son como particiones, la memoria global es como el storage remoto y la shared memory es el caché local; optimizar un kernel se parece a optimizar un job de Spark: minimizar movimiento de datos."
