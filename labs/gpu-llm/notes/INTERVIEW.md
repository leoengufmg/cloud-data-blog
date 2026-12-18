# Banco de preguntas de entrevista — de básico a avanzado

Cubre lo que pide la oferta: arquitectura GPU, C++, CUDA, optimización, kernels de LLM, WebGPU/WGSL, GLSL y diseño de tareas.

**Cómo practicar:** tapa la respuesta, responde en voz alta en ~2 minutos y compara. Marca con ✅ las que dominas.
**Prioridad para nivel advanced:** 21–55, 63–70 y 88–95.

---

## Nivel 1 — Básico

### Arquitectura GPU
1. **¿CPU o GPU, qué cambia?** → La CPU optimiza la latencia, con pocos núcleos potentes. La GPU optimiza el throughput, con miles de hilos simples.
2. **¿Qué es un SM?** → El streaming multiprocessor, el bloque que se repite en el chip: núcleos, registros, shared memory y planificador.
3. **¿Qué es un warp?** → 32 hilos que ejecutan la misma instrucción a la vez (modelo SIMT).
4. **¿Cómo esconde la GPU la latencia?** → Cambiando a otro warp listo mientras unos esperan datos de memoria.
5. **¿Qué tipos de memoria hay?** → Registros, shared/L1, L2, memoria global (HBM/GDDR), memoria constante y memoria del host.
6. **¿Por qué los LLMs entrenan en GPU?** → Porque casi todo el cómputo son multiplicaciones de matrices, que son masivamente paralelas.

### C++ para el host
7. **¿Puntero o referencia?** → Un puntero puede ser nulo y reasignarse; una referencia es un alias fijo.
8. **¿Qué es RAII?** → Atar un recurso a la vida de un objeto. Por ejemplo, una clase que llama `cudaFree` en su destructor.
9. **¿`unique_ptr` o `shared_ptr`?** → `unique_ptr` tiene un solo dueño y no cuesta nada extra. `shared_ptr` tiene dueños compartidos y lleva un contador de referencias.
10. **¿Qué es la semántica de movimiento?** → Transferir un recurso sin copiarlo (`std::move`). Es clave para buffers grandes.
11. **¿Para qué sirven los templates?** → Para escribir código genérico, como un kernel para `float`, `half` o `double`, sin duplicarlo.
12. **¿Stack o heap?** → El stack es automático y rápido; el heap es dinámico (`new`/`malloc`) y hay que liberarlo.

### CUDA básico
13. **¿Qué es un kernel?** → Una función `__global__` que corre en la GPU y se lanza con `<<<grid, block>>>`.
14. **¿Cómo se calcula el índice global?** → `blockIdx.x * blockDim.x + threadIdx.x`.
15. **¿Por qué hace falta un bounds check?** → Porque el número de hilos se redondea hacia arriba, así que sobran hilos fuera del arreglo.
16. **¿`__global__`, `__device__` o `__host__`?** → Se llama desde el host y corre en GPU / se llama y corre en GPU / corre en CPU.
17. **¿Cuál es el flujo básico de un programa?** → `cudaMalloc`, luego `cudaMemcpy` del host al device, el kernel, `cudaMemcpy` de vuelta y `cudaFree`.
18. **¿Cuántos hilos puede tener un bloque?** → Hasta 1024. Conviene usar múltiplos de 32 (128, 256).
19. **¿Cómo se manejan los errores?** → Revisando el `cudaError_t` de cada llamada y `cudaGetLastError()` después de cada kernel.
20. **¿Por qué los kernels son asíncronos?** → El host lanza el kernel y sigue; se sincroniza con `cudaDeviceSynchronize` o con eventos.

---

## Nivel 2 — Intermedio

### Memoria y ejecución
21. **¿Qué es coalescing?** → Que los hilos vecinos lean direcciones contiguas, así el warp hace pocas transacciones.
22. **¿Qué pasa con un acceso con stride?** → Se desperdicia ancho de banda porque se leen bytes que no se usan.
23. **¿Qué es la divergencia de warp?** → Si los hilos de un warp toman ramas distintas, el warp ejecuta las dos en serie.
24. **¿Qué es occupancy?** → Los warps activos frente al máximo posible. La limitan los registros, la shared memory y el tamaño de bloque.
25. **¿Más occupancy siempre es mejor?** → No. Un kernel con buen paralelismo a nivel de instrucción (ILP) puede rendir mejor con menos occupancy.
26. **¿Qué es la shared memory?** → Un scratchpad dentro del chip, compartido por el bloque y manejado por el programador.
27. **¿Qué es un bank conflict?** → Cuando varios hilos acceden al mismo banco de shared memory, esos accesos se serializan. Se arregla con padding (`[TILE][TILE+1]`).
28. **¿Cuándo usar `__syncthreads()`?** → Entre escribir y leer shared memory. Nunca dentro de una rama divergente.
29. **¿Para qué sirve la memoria constante?** → Para datos de solo lectura que todo el warp lee igual (broadcast).
30. **¿Qué es register spilling?** → Cuando faltan registros, las variables pasan a memoria local, que es lenta. Se ve con `-Xptxas -v`.

### Patrones paralelos
31. **¿Cómo se optimiza una reducción?** → Primero atomic, luego árbol en shared memory, luego warp shuffle con un atomic por bloque.
32. **¿Qué es un warp shuffle?** → Intercambiar registros entre los hilos de un warp sin pasar por shared memory (`__shfl_down_sync`).
33. **¿Qué es un grid-stride loop?** → Cada hilo procesa varios elementos con un salto de `gridDim * blockDim`, así se cubre cualquier N.
34. **¿Qué es un scan (prefix sum)?** → Sumas acumuladas en paralelo (Blelloch o Hillis-Steele). Se usa en compactación y ordenamiento.
35. **¿Qué es un histograma en GPU?** → Atomics en shared memory por bloque y luego una combinación en memoria global.
36. **¿Qué es un atomic y cuánto cuesta?** → Una operación indivisible que se serializa cuando hay contención.

### GEMM
37. **¿Por qué GEMM es tan importante?** → Porque es más del 80–90% de los FLOPs de un transformer.
38. **¿Qué problema tiene el GEMM naive?** → Cada hilo vuelve a leer filas y columnas desde memoria global.
39. **¿Cómo funciona el tiling?** → Se cargan bloques de A y B en shared memory y se reutilizan TILE veces.
40. **¿Qué es register tiling?** → Cada hilo calcula varias salidas (por ejemplo 4×4) con más reutilización en registros.
41. **¿Qué son las cargas vectorizadas?** → Leer con `float4`: menos instrucciones y mejor ancho de banda.
42. **¿Cómo se calculan los GFLOP/s de un GEMM?** → `2·M·N·K / tiempo`.

### Medición y profiling
43. **¿Cómo se mide el tiempo de un kernel?** → Con `cudaEvent`, una ejecución de calentamiento y el promedio de varias corridas.
44. **¿Cómo se calcula el ancho de banda efectivo?** → (bytes leídos + escritos) / tiempo, comparado con el pico de la GPU.
45. **¿Qué es el modelo roofline?** → El rendimiento máximo según la intensidad aritmética (FLOPs por byte). Dice si un kernel está limitado por memoria o por cómputo.
46. **¿Nsight Systems o Nsight Compute?** → Systems muestra la línea de tiempo (copias, kernels, huecos). Compute analiza un kernel: SOL, occupancy, stalls y memoria.
47. **¿Qué es compute-sanitizer?** → Una herramienta que detecta accesos fuera de rango, race conditions y memoria no inicializada.

### Streams y transferencias
48. **¿Qué es un stream?** → Una cola de operaciones en orden. Distintos streams pueden solaparse.
49. **¿Qué es la pinned memory?** → Memoria del host bloqueada en RAM. Permite `cudaMemcpyAsync` y transferencias más rápidas.
50. **¿Cómo se solapan copia y cómputo?** → Dividiendo los datos en partes y usando varios streams.
51. **¿Qué es la unified memory?** → `cudaMallocManaged`: los datos migran solos entre CPU y GPU. Es cómoda, pero puede ser lenta si no das pistas.

---

## Nivel 3 — Avanzado

### Kernels de LLM
52. **¿Por qué el softmax resta el máximo?** → Para evitar overflow en `exp()`. El resultado es idéntico.
53. **¿Cómo es un softmax eficiente?** → Un bloque por fila, con reducciones de max y suma en warp/shared memory.
54. **¿Qué es el online softmax?** → Calcular el max y la suma en una pasada, reescalando cuando aparece un máximo nuevo.
55. **¿Cómo funciona FlashAttention?** → Procesa Q, K y V por bloques en SRAM con online softmax y nunca guarda la matriz N×N. La memoria baja de O(N²) a O(N).
56. **¿Qué mejoran FlashAttention 2 y 3?** → Mejor paralelismo por secuencia y reparto entre warps. La versión 3 aprovecha funciones de Hopper (TMA, operaciones asíncronas, FP8).
57. **¿LayerNorm o RMSNorm?** → RMSNorm no resta la media: es más simple y lo usan Llama y otros modelos.
58. **¿Qué es la fusión de kernels?** → Unir operaciones (bias + GELU, residual + norm) para leer y escribir memoria una sola vez.
59. **¿Qué es el KV cache?** → Guardar K y V de los tokens anteriores en inferencia. Está limitado por memoria; PagedAttention lo organiza por páginas.
60. **¿Cómo es el backward del softmax?** → `dx = y ⊙ (dy − sum(dy ⊙ y))`.
61. **¿Cómo es el backward de un GEMM?** → `dA = dC·Bᵀ` y `dB = Aᵀ·dC`, o sea dos GEMMs más.
62. **¿Cuántos FLOPs cuesta entrenar?** → Aproximadamente 6 × parámetros × tokens.

### Precisión mixta
63. **¿FP32, FP16, BF16 o FP8?** → FP16 tiene poco rango; BF16 tiene el rango de FP32 con menos precisión; FP8 (E4M3/E5M2) necesita factores de escala.
64. **¿Por qué se acumula en FP32?** → Para no perder precisión al sumar muchos productos.
65. **¿Qué es el loss scaling?** → Multiplicar la pérdida para que los gradientes FP16 no se vuelvan cero (underflow).
66. **¿Por qué `__expf` en vez de `expf`?** → `__expf` es una función intrínseca rápida con menos precisión. Hay que saber cuándo es aceptable.

### Tensor Cores y bibliotecas
67. **¿Qué son los Tensor Cores?** → Unidades que hacen multiplicaciones de matrices pequeñas (por ejemplo 16×16×16) en FP16/BF16/TF32/FP8.
68. **¿Qué son WMMA y MMA/PTX?** → WMMA es la API de alto nivel para Tensor Cores; MMA (PTX) da más control y rendimiento.
69. **¿Qué son CUTLASS y CuTe?** → Las plantillas C++ de NVIDIA para GEMM de alto rendimiento.
70. **¿Qué es Triton?** → Un lenguaje en Python para escribir kernels por bloques; el compilador se encarga de la memoria y el tiling.
71. **¿cuBLAS, cuDNN o NCCL?** → cuBLAS es álgebra lineal, cuDNN son primitivas de redes neuronales y NCCL es comunicación entre GPUs (all-reduce).
72. **¿Qué trajo Hopper?** → TMA (copias asíncronas de tensores), thread block clusters, distributed shared memory y FP8.

### Entrenamiento distribuido
73. **¿Data, tensor o pipeline parallel?** → Data parallel divide el batch, tensor parallel divide las matrices y pipeline parallel divide las capas.
74. **¿Qué es all-reduce?** → Sumar los gradientes de todas las GPUs. Se hace con NCCL sobre NVLink o InfiniBand.
75. **¿Qué son ZeRO y FSDP?** → Repartir los estados del optimizador, los gradientes y los parámetros entre GPUs para ahorrar memoria.

### Integración con C++ y PyTorch
76. **¿Cómo se integra un kernel con PyTorch?** → Con `torch.utils.cpp_extension` y pybind11: se reciben `torch::Tensor` y se lanza el kernel en el stream actual.
77. **¿Qué hay que verificar en los tensores?** → Que estén en GPU, que sean contiguos y su dtype. Se usan `TORCH_CHECK`.
78. **¿Qué son los CUDA Graphs?** → Capturar una secuencia de kernels y relanzarla con menos overhead de CPU.

### WebGPU / WGSL
79. **¿Cuál es el flujo de WebGPU?** → Adapter, device, buffers, bind group, compute pipeline, command encoder, dispatch y submit.
80. **¿Qué conceptos de CUDA equivalen en WGSL?** → Un block es un workgroup, `__shared__` es `var<workgroup>` y `__syncthreads` es `workgroupBarrier()`. El índice global es `global_invocation_id`.
81. **¿Uniform o storage buffer?** → Uniform es pequeño y de solo lectura; storage es grande y se puede leer y escribir.
82. **¿Qué limitaciones tiene WebGPU?** → Límites de workgroup (típicamente 256 invocaciones), sin shuffles garantizados (hay extensiones de subgroups), sin Tensor Cores directos y lectura asíncrona con `mapAsync`.
83. **¿Cómo se mide el tiempo en WebGPU?** → Con timestamp queries, si el navegador las soporta, o con `performance.now()` incluyendo las copias.

### GLSL / Vulkan
84. **¿Cómo es un compute shader en GLSL?** → `layout(local_size_x=…)`, buffers `std430`, `gl_GlobalInvocationID` y `shared` con `barrier()`.
85. **¿Qué son SPIR-V y el pipeline de Vulkan?** → GLSL se compila a SPIR-V con glslangValidator. Luego vienen los descriptor sets, push constants y `vkCmdDispatch`.
86. **¿Gráficos o compute?** → Los shaders de vértices y fragmentos son el pipeline gráfico; el compute shader es de propósito general.
87. **¿CUDA, WGSL o GLSL, cuándo cada uno?** → CUDA para máximo rendimiento en NVIDIA; WebGPU para correr en el navegador en cualquier GPU; GLSL/Vulkan para multiplataforma nativo y gráficos.

### Diseño de tareas para entrenar LLMs (el núcleo del puesto)
88. **¿Qué hace buena una tarea?** → Un enunciado sin ambigüedad, una firma exacta, verificación automática y que no se resuelva memorizando.
89. **¿Qué incluye una tarea?** → Enunciado, restricciones, solución de referencia, grader, casos límite y rúbrica.
90. **¿Qué casos límite incluir?** → N=1, N que no es múltiplo de 32, valores extremos o NaN, filas enmascaradas completas y punteros no alineados.
91. **¿Cómo eliges las tolerancias?** → Referencia en double y atol/rtol según el dtype y el orden de las sumas.
92. **¿Cómo evitas las trampas?** → Entradas aleatorias, casos ocultos, verificar que no se use cuBLAS y medir que el rendimiento sea plausible.
93. **¿Cómo evalúas el rendimiento de forma justa?** → Calentamiento, varias corridas, mediana, umbral relativo a un baseline y la misma GPU.
94. **¿Cómo diseñas una tarea de bug-hunting?** → Un kernel con un error sutil (race condition, falta de sincronización, off-by-one) y su explicación esperada.
95. **¿Cómo mides la dificultad de una tarea?** → Probándola con modelos y personas, por cuántos la resuelven y por cuántos conceptos combina.

### Preguntas de comportamiento
96. **¿Por qué pasar de Data Engineering a GPU?** → Ya optimizas throughput y movimiento de datos; una GPU es un cluster en un chip: los bloques son las particiones y la shared memory es el caché local.
97. **Cuéntame una optimización que hiciste.** → Usa tu caso del lab: de naive a tiled, con números medidos.
98. **¿Cómo depuras un kernel que da resultados incorrectos?** → Tamaño pequeño, comparación con CPU, compute-sanitizer, `printf` en un solo hilo y aislar la sincronización.

---

## Live coding típico (en orden de dificultad, sin mirar)

1. Vector add.
2. Reducción con shared memory y warp shuffle.
3. Transposición de matriz sin bank conflicts.
4. GEMM tiled 16×16.
5. Softmax por filas, un bloque por fila.
6. RMSNorm fusionado.
7. Tiled GEMM en WGSL.
8. Atención simplificada con online softmax.

> Consejo: graba tus respuestas y compáralas con tus notas de cada día.
