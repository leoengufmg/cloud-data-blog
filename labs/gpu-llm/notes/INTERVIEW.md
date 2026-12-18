# Banco de preguntas de entrevista (responder en voz alta, 2 min cada una)

## Arquitectura
1. ¿Qué es un warp y qué pasa cuando hay divergencia?
2. Diferencia entre shared memory, L1, L2 y memoria global. Latencias aproximadas.
3. ¿Qué es occupancy y por qué más occupancy no siempre es más rápido?
4. ¿Qué es memory coalescing? Dibuja un patrón bueno y uno malo.
5. Explica el modelo Roofline. ¿GEMM es compute-bound o memory-bound? ¿Y softmax?

## CUDA
6. ¿Cuándo hace falta `__syncthreads()`? ¿Qué pasa si está dentro de un `if` divergente?
7. ¿Qué son los bank conflicts y cómo se evitan (padding `[TILE][TILE+1]`)?
8. ¿Cómo medirías correctamente el tiempo de un kernel?
9. Streams, pinned memory y solapamiento de copia y cómputo.
10. ¿Qué te muestra Nsight Compute que no muestra Nsight Systems?

## LLMs
11. ¿Por qué el softmax resta el máximo? Explica el online softmax.
12. ¿Cómo reduce FlashAttention el uso de memoria de O(N²) a O(N)?
13. FP16 vs BF16 vs FP8: rango, precisión, cuándo usar cada uno.
14. ¿Qué es la fusión de kernels y por qué acelera LayerNorm+GELU?
15. ¿Qué son los Tensor Cores y qué restricciones de forma/tipo tienen?

## WebGPU / GLSL
16. Mapea conceptos: block↔workgroup, `__shared__`↔`var<workgroup>`/`shared`, `__syncthreads`↔`workgroupBarrier`/`barrier`.
17. ¿Qué limita a WebGPU frente a CUDA (sin warp shuffles garantizados, límites de workgroup, sin tensor cores directos)?
18. Bind groups, layouts y uniform vs storage buffers.

## Diseño de tareas (el núcleo del puesto)
19. ¿Qué hace que una tarea de GPU sea buena para entrenar un LLM? (verificable, sin ambigüedad, con casos borde, no memorizable)
20. ¿Cómo eliges tolerancias numéricas para un grader?
21. ¿Cómo evitas que una solución "haga trampa" (p.ej. hardcodear salidas o llamar cuBLAS)?
22. Diseña en 5 min una tarea sobre reducción con un caso adversarial.

## Live coding (sin mirar)
- Reducción con shared memory + warp shuffle.
- GEMM tiled 16×16.
- Softmax por filas, un bloque por fila.

> Consejo: graba tus respuestas y compáralas con tus notas de cada día.
