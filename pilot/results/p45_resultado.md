# p45 · p32 con un modelo de riesgo completo

Preregistro: `results/p45_preregistro.json` (código sin cambios desde la congelación, comprobado por huella). 178 meses, 2012-02..2026-11.

## Decisión: **NO_AYUDA**
R1 (principal) da un Sharpe neto de 0,23 frente a 0,29 de p32 (diferencia −0,06, p = 0,62) y también empeora en LISTA (0,10 frente a 0,22).

| TODOS | p32 | R1 riesgo completo | R2 valores de p32, pesos óptimos | R3 riesgo diagonal |
|---|---|---|---|---|
| Sharpe bruto (L2) | 0,53 | 0,41 | 0,67 | 0,58 |
| **Sharpe neto (L3)** | **0,29** | **0,23** | 0,47 | 0,46 |
| t NW | 1,44 | 0,92 | 1,85 | 2,16 |
| Rentabilidad bruta / neta anual | 1,54 % / 0,86 % | 0,53 % / 0,29 % | 1,04 % / 0,72 % | 1,06 % / 0,84 % |
| Volatilidad | 2,9 % | 1,3 % | 1,5 % | 1,8 % |
| Coste anual / rotación mensual | 0,69 % / 29 % | 0,23 % / 10 % | 0,32 % / 14 % | 0,22 % / 10 % |
| Caída máxima | −5,2 % | −2,9 % | −2,6 % | −3,4 % |
| Neto 2012-17 / 2018-21 / 2022-26 | 0,54 / −0,01 / 0,29 | 0,49 / 0,02 / 0,05 | 0,76 / 0,37 / 0,21 | 0,68 / 0,06 / 0,51 |
| Diferencia neta con p32 (p una cola) | — | −0,06 (0,62) | +0,17 (0,17) | +0,16 (0,045) |

| LISTA_DARWINEX | p32 | R1 | R2 | R3 |
|---|---|---|---|---|
| Sharpe bruto / neto | 0,44 / 0,22 | 0,29 / 0,10 | 0,59 / 0,41 | 0,42 / 0,30 |
| Diferencia neta (p una cola) | — | −0,12 (0,72) | +0,18 (0,12) | +0,07 (0,24) |

PBO 0,40. DSR del mejor (R2) con N = 27: 0,41. Alfa frente a FF5 + momentum: p32 0,52 % (t 0,85); R1 0,18 % (0,59); R2 0,71 % (1,95); R3 0,68 % (1,69).

## Lectura
1. **El modelo de riesgo hizo su trabajo, pero se llevó la prima.** R1 baja la volatilidad un 57 % y la rentabilidad bruta un 66 %. Es el aviso del preregistro: es compatible con que buena parte de la prima de p32 pague por riesgo común. La mejora del 47 % con placebo no se trasladó.
2. **R3 frente a R1 (0,46 frente a 0,23):** quitar las covarianzas mejora. Lo que ayuda en R3 es operar más despacio y dar menos peso a los valores más volátiles, no el modelo de riesgo.
3. **R2 y R3 son descriptivas.** No sustituyen a p32: R3 tiene p = 0,045 en TODOS, pero 0,24 en LISTA y es una de tres variantes (con BH, 0,13). Pueden seguirse en paralelo en demo.
4. Según el preregistro, no se prueban más K, ventanas, ritmos ni topes en esta muestra.

## Redondeo a acciones enteras (R1, LISTA, última señal)
Riesgo del error sobre el de la cartera: 84 % con 100.000 $, 30 % con 250.000 $ y 9 % con 1.000.000 $.
