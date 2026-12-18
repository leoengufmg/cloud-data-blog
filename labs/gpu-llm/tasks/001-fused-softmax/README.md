# Tarea 001 — Softmax fusionado con máscara causal

## Enunciado
Implementa `void masked_softmax(const float* scores, float* out, int rows, int cols)` en CUDA,
donde `scores` es row-major `[rows, cols]`, y para la fila `r` los elementos `j > r % cols`
deben tratarse como `-inf` (máscara causal de atención). Un solo kernel, sin bibliotecas.

## Restricciones
- Debe ser numéricamente estable para valores de hasta ±1e4.
- `cols` puede no ser múltiplo de 32 (prueba 1, 31, 1000, 4096).

## Grader
- Comparar con referencia CPU en double, `atol=1e-5, rtol=1e-4`.
- Ninguna salida puede ser NaN; posiciones enmascaradas deben ser exactamente 0.

## Trampas esperadas
- `exp(x)` sin restar el máximo → inf/NaN.
- Fila con un solo elemento válido.
- Reducción con hilos inactivos que no aportan identidad (-inf para max, 0 para suma).

## TODO (tú)
Escribe `reference.cu` y `test.cu`. (Día 26)
