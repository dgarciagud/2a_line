# p50 · La mezcla de p49 en 2012-2026: resultado

**NO_AYUDA.** Única ejecución, código congelado. La idea queda cerrada en 2012-2026: sin variantes.

| Sharpe neto | TODOS | LISTA_DARWINEX | 2012-16 | 2017-21 | 2022-26 |
|---|---|---|---|---|---|
| V0 (p32) | 0,29 | 0,22 | 0,42 | 0,20 | 0,29 |
| M (modelo residual) | 0,17 | 0,10 | 0,67 | 0,08 | -0,08 |
| **MEZCLA** | **0,26** | **0,17** | 0,65 | 0,17 | 0,07 |
| V0RES (descriptiva) | 0,15 | 0,16 | 0,39 | -0,16 | 0,27 |

Los tramos son de TODOS.

| Condición | Resultado | |
|---|---|---|
| MEZCLA mejora a V0 en los dos universos | -0,03 y -0,05 | no |
| Sharpe neto >= 0,60 (fuerte) o >= 0,30 (indicio) | 0,26 | no |
| t de la alfa neta de M >= 2 (fuerte) o >= 1 (indicio) | 0,24 | no |

Error de la diferencia: 0,18. DSR: 0,15 con 29 pruebas y 0,07 con 99.

## Diagnóstico posterior (descriptivo)
IC mensual con el residuo de B1 (error de cada media, unos 0,009):

| Base y años | M1 | M2 | p32 |
|---|---|---|---|
| CPZ 2007-2011 | 0,020 | 0,021 | 0,018 |
| CPZ 2012-2016 | 0,026 | 0,026 | 0,016 |
| Motor 2012-2016 | 0,019 | 0,016 | 0,010 |
| Motor 2017-2021 | -0,002 | 0,003 | 0,004 |
| Motor 2022-2026 | 0,005 | 0,004 | 0,009 |

- El cambio de base explica solo parte: en los mismos años el motor conserva entre el 60 y el 75 % del IC de CPZ.
- La caída grande es a partir de 2017. No se puede separar del todo el desgaste de la señal del hecho de que el modelo queda fijo en 2017, pero p32, que no aprende nada, también tiene un IC bajo en esos años.
- En 1987-2011 el IC de M era 0,040.
- V0RES no repite en 2012-2026 la ventaja que tuvo en CPZ.

## Nota del 25-12-2026 (p70)
Las traducciones de características de esta prueba no medían lo mismo que en CPZ: parecido medio de 0,67 por rangos (AC 0,07, DPI2A 0,07, OA 0,11, D2P 0,25). La comprobación de entonces (perfil de correlaciones, 0,85) no lo detectó. Con esas traducciones, un LightGBM de prueba da predicciones con un parecido de 0,83 a las de CPZ, así que el error explica solo una parte del fallo. El resultado no se recalcula.
