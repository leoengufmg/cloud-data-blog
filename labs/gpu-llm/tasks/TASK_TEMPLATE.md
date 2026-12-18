# Tarea: <nombre corto>

> El puesto pide "crear tareas de programación GPU que apoyen el entrenamiento y evaluación de LLMs".
> Una buena tarea es: clara, verificable automáticamente, difícil de "adivinar" y con trampas realistas.

## 1. Enunciado (lo que ve el modelo/candidato)
- Qué implementar, firma exacta de la función, restricciones (no usar cuBLAS, FP32, etc.).

## 2. Contexto y entradas
- Tamaños, layout (row-major), rangos de valores, casos borde (N no múltiplo de 32, N=1, valores grandes).

## 3. Solución de referencia
- Archivo `reference.cu` que compila y pasa todos los tests.

## 4. Tests / grader
- Correctitud: comparación con CPU (atol/rtol justificados).
- Rendimiento (opcional): umbral mínimo vs. baseline naive.
- Casos adversariales: overflow en exp, tamaños impares, punteros alineados/no alineados.

## 5. Rúbrica
| Criterio | Peso |
|---|---|
| Correcto en todos los casos | 50% |
| Numéricamente estable | 20% |
| Rendimiento ≥ X GB/s o GFLOP/s | 20% |
| Código claro y sin race conditions | 10% |

## 6. Errores comunes esperados
- Olvidar `__syncthreads()`, bank conflicts, no restar el max en softmax…
