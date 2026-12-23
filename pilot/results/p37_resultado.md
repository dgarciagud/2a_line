# p37 · Etapa A: selección dentro de familia con los 212 predictores de OSAP (grandes empresas, 2000-2025)

Preregistro: `results/p37_preregistro.json` (hechos previos en `p37_hechos_previos.json`). Código: `src/p37_osap_seleccion.py`. Datos: `p37_resultado.json`, `p37_series.csv`.

## Decisión preregistrada: **SELECCION_NO_AYUDA**

S5 (las 5 mejores de cada familia, sin repetidas) supera a S0 (todas a igual peso) en solo **+0,03** de Sharpe, con t 1,37. El PBO entre reglas es **0,53**. Fallan las tres condiciones. No se construirán señales de OSAP para elegir dentro de familia (no hay etapa B).

## Multitema bruto, fuera de muestra 2000-01..2025-12 (312 meses)

| Regla | Sharpe | Rent. anual | Vol | Máx. caída | 2000-12 | 2013-25 | Dif. vs S0 (t de la dif. mensual) | Corr. con S0 |
|---|---|---|---|---|---|---|---|---|
| S0 todas | 1,00 | 2,6 % | 2,6 % | −5,1 % | 0,91 | 1,23 | — | — |
| S1 la mejor | 0,82 | 3,0 % | 3,7 % | −8,5 % | 1,02 | 0,56 | −0,18 (0,77) | 0,72 |
| **S5 principal** | **1,03** | 2,9 % | 2,8 % | −5,4 % | 1,02 | 1,05 | **+0,03 (1,37)** | 0,91 |
| S1 móvil 10 años | 0,93 | 4,4 % | 4,7 % | −7,1 % | 0,85 | 0,99 | −0,07 (2,57*) | 0,63 |
| S5 móvil 10 años | 1,09 | 2,9 % | 2,7 % | −5,2 % | 1,04 | 1,22 | +0,09 (1,51) | 0,92 |

\* La t es de la diferencia de rentabilidad: S1_M10 gana más (+1,8 pp/año) asumiendo mucho más riesgo, y su Sharpe es menor.

- **PBO entre reglas:** 0,53. La regla que gana en una mitad de la muestra queda por debajo de la mediana en la otra la mitad de las veces.
- **Sharpe deflactado de la mejor (S5_M10, N=5):** 1,00. Esto contrasta que su Sharpe sea mayor que cero, no que supere a S0. Que el multitema tiene prima en grandes empresas ya se sabía (p31).

## Sensibilidades (descriptivas)

| Variante | Sharpe |
|---|---|
| S0 sin restricción de publicación | 1,25 (frente a 1,00) |
| S5 sin restricción de publicación | 1,37 (frente a 1,03) |
| S0 sin Short-Term Reversal | 1,06 |
| S5 sin Short-Term Reversal | 1,09 |

Usar señales antes de que se publicaran infla el Sharpe en 0,25–0,35, más que cualquier diferencia entre reglas.

## Por familia (Sharpe S0 → S5, t de la diferencia)

| Familia | S0 | S5 | t |
|---|---|---|---|
| Profitability | 0,57 | 0,66 | 2,36 |
| Low Risk | 0,21 | 0,40 | 1,02 |
| Size | 0,03 | 0,11 | 0,83 |
| Low Leverage | −0,11 | −0,05 | 0,99 |
| Sin tema | 0,51 | 0,54 | 0,38 |
| Debt Issuance | 0,42 | 0,44 | 0,01 |
| Momentum | 0,35 | 0,36 | −0,92 |
| Quality | 0,23 | 0,23 | — |
| Seasonality | 0,24 | 0,24 | — |
| Short-Term Reversal | 0,07 | 0,07 | −0,16 |
| Investment | 0,52 | 0,52 | 0,45 |
| Value | 0,41 | 0,40 | −0,53 |
| Profit Growth | 0,38 | 0,36 | 0,40 |
| Accruals | 0,21 | 0,05 | −1,21 |

En Quality y Seasonality (5 señales o menos), S5 y S0 coinciden.

Una familia de 14 mejora con t > 2 (Profitability). Es lo que cabe esperar por azar.

## Lectura

1. **Elegir la mejor de cada familia empeora** (S1, −0,18 de Sharpe). Elegir las 5 mejores queda igual que promediar todas.
   - Es lo mismo que vimos en nuestro panel: en p36, R1 no mejoró a p32 en la lista de Darwinex.
   - Y es coherente con JKP: la dispersión real dentro de una familia es pequeña.
2. **El rendimiento por familia en grandes empresas es modesto** (0,1–0,6). Lo que da un Sharpe de 1,0 es combinar unos 200 predictores de 14 familias.
   - Comparación: nuestras 42 características dan 0,41 bruto (L0 2015–2021, p35); OSAP da 1,0 bruto en 2000–2025. Los periodos y universos no coinciden.
   - Esto sugiere que la palanca es la amplitud (más señales poco correlacionadas, promediadas), no la selección.
   - Pero muchas de esas señales usan datos que no tenemos (analistas, opciones, 13F), y las cifras son brutas.
3. **Lo que hace la regla elegida refleja ese problema de datos.** En 2025, S5 elige muchas señales de analistas, opciones y 13F (AnalystRevision, CPVolSpread, IO_ShortInterest, sfe…), que no podríamos construir.

## Avisos

- Rentabilidades brutas y universo de grandes empresas de OSAP (ME > p20 de NYSE), no el S&P 500.
- La asignación a familias por correlación es imperfecta (por ejemplo, MomSeason acaba en Low Leverage).
