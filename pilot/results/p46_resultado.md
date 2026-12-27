# p46 · Señales lentas y rápidas

Preregistro: `results/p46_preregistro.json` (código sin cambios, comprobado por huella).

## Decisión: **NO_AYUDA** · la fase A no supera el filtro y la fase B (2012-2026) no se ejecuta

Fase A: CPZ, 500 mayores empresas, 540 meses (1967-2011), coste 10 pb.

| | V0 (como p32) | **V1 lenta elige, rápida marca el momento** | Placebo (media de 39) | Solo lenta | Dos carteras 50/50 |
|---|---|---|---|---|---|
| Sharpe sin costes | 1,05 | 1,01 | — | 0,77 | 1,27 |
| **Sharpe neto** | **0,93** | **0,95** | 0,71 | 0,69 | 0,98 |
| Rentabilidad neta anual | 4,2 % | 3,7 % | — | 3,1 % | 3,3 % |
| Volatilidad | 4,5 % | 3,9 % | — | 4,5 % | 3,4 % |
| Rotación mensual | 23 % | 10 % | 11 % | 14 % | 42 % |
| Neto 1967-86 / 1987-2000 / 2001-11 | 1,42 / 0,88 / 0,40 | 1,34 / 0,89 / 0,52 | — | 1,04 / 0,72 / 0,27 | 1,52 / 0,74 / 0,49 |
| Diferencia neta con V0 (p una cola) | — | **+0,02 (0,375)** | — | −0,24 (1,00) | +0,05 (0,36) |

| Filtro | Exigido | Obtenido | |
|---|---|---|---|
| Mejora neta | ≥ 0,10 | 0,02 | no |
| p | < 0,05 | 0,375 | no |
| Mejora 2001-2011 | > 0 | +0,12 | sí |
| Mejor que el placebo | p < 0,05 | 0,025 (supera a los 39; desviación 0,04) | sí |

## Lectura
1. **La señal rápida sí sirve para elegir el momento:** 0,95 frente a 0,71 con la misma espera al azar.
2. **Pero no supera a mezclarla en la puntuación,** que ya recoge esa información: V1 pierde 0,04 sin costes y ahorra lo justo para empatar. No es falta de potencia: el error es 0,06 y se podía detectar una mejora de 0,10-0,15.
3. **Quitar la rápida es peor** (−0,24), como apuntaba p33.
4. El Sharpe de V0 cae de 1,42 a 0,40 entre 1967-86 y 2001-11. Es coherente con el 0,29 de p32 en 2012-26, aunque el universo de señales no es idéntico.
5. Avisos previstos: CPZ mensual usa el mismo cierre para señal y compra e infla la reversión; esto favorece a todas las reglas con señal rápida.
6. La mejora de 2001-2011 (+0,12) es un subperiodo y no abre la fase B. No se prueban variantes de esta regla en 2012-2026.
