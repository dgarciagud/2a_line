# p35 · Walk-forward de reglas de selección dentro de cada familia

Preregistro: `results/p35_preregistro.json` (hechos previos en `p35_hechos_previos.json`). Código: `src/p35_walkforward.py`. Datos: `p35_resultado.json`, `p35_series_netas.csv`, `p35_L0_reglas.csv`.

## Decisión preregistrada: **SE_MANTIENE_P32**

R4 (pesos por Sharpe encogido con la historia JKP 1963→t) da un Sharpe neto fuera de muestra (2015-01..2021-12, TODOS) de **0,35**, frente a **0,33** de R0 (p32). La regla exigía al menos 0,43. El PBO entre reglas (0,10) sí cumplía.

## Resultado no previsto: R1 (descriptiva)

R1 (la mejor característica de cada familia por Sharpe pasado, ventana creciente con nuestros datos, reselección anual) es la mejor regla con diferencia. En el preregistro yo había previsto que empeoraría: me equivoqué.

## L3 neto fuera de muestra 2015-2021 (84 meses)

| Regla | TODOS | t NW | Bruto | 2015-17 | 2018-21 | Rotación | Dif. vs R0 (t) | LISTA | Dif. LISTA (t) |
|---|---|---|---|---|---|---|---|---|---|
| R0 = p32 | 0,33 | 1,04 | 0,57 | 0,72 | 0,06 | 29 % | — | 0,17 | — |
| **R1 la mejor de cada familia** | **0,79** | **2,23** | 1,10 | 0,95 | **0,63** | 33 % | +0,46 (1,53) | **0,58** | +0,41 (1,21) |
| R2 Sharpe > 0 | 0,43 | 1,42 | 0,67 | 0,66 | 0,23 | 27 % | +0,10 (0,37) | 0,13 | −0,04 |
| R3 encogida, nuestros datos | 0,30 | 0,94 | 0,54 | 0,74 | −0,04 | 29 % | −0,03 | 0,10 | −0,07 |
| **R4 encogida, JKP (principal)** | **0,35** | 1,04 | 0,62 | 0,75 | 0,03 | 31 % | +0,02 (0,09) | 0,20 | +0,03 |
| R5 momentum de factores | 0,09 | 0,31 | 0,33 | 0,75 | −0,44 | 32 % | −0,24 (−1,01) | −0,12 | −0,29 |

- **L0 bruto fuera de muestra:** R0 0,41 · R1 0,90 · R2 0,81 · R3 0,54 · R4 0,55 · R5 0,30.
- **Rentabilidad neta de R1:** 2,0 % anual con una volatilidad del ~2,5 % y una máxima caída del −3,8 %, con un bruto del 100 %.
- **Comprobación:** la serie L0 de R0 reproduce la de p32 (correlación 1,000).

## PBO (CSCV)

| Conjunto | PBO |
|---|---|
| Entre reglas, L3 neto 2015-21 (S=12) | 0,10 |
| Entre reglas, L0 2015-21 (S=12) | 0,44 |
| Entre las 42 características, 2012-21 (S=16) | 0,40 |
| Dentro de familia, media (S=16) | 0,52 |

Dentro de familia, el PBO va de 0,08 a 0,98:
- Bajo en Seasonality (0,08), Low Leverage (0,12), Debt Issuance (0,12), Value (0,17) y Profit Growth (0,21).
- Alto en Size (0,98), Accruals (0,91), Profitability (0,89), Short-Term Reversal (0,87) y Quality (0,84).

## Qué elige R1

La selección es estable desde 2016–2017: cash_at, coskew, rmax5_21d, capx_gr, saleq_su, eqpo_me, noa_at, at_turnover/gp_at, ope_be/ni_be, ret_6_1/ret_12_1, oaccruals_ni, ret_1_0 y ami_126d. En la práctica, 2018–2021 es un fuera de muestra de una selección hecha con 2012–2017, y da 0,63 neto.

Mi lectura anterior era incompleta. Varias ganadoras de 2012–17 fallaron en 2018–21 (saleq_su, capx_gr), pero otras aguantaron (cash_at, coskew, at_turnover). Al promediar 13 temas, el conjunto salió bien.

Rentabilidad neta por año, en % (TODOS):

| Año | R0 | R1 | R4 |
|---|---|---|---|
| 2015 | 0,2 | 0,3 | −0,7 |
| 2016 | 2,7 | 0,9 | 3,5 |
| 2017 | 2,7 | 5,7 | 3,3 |
| 2018 | −0,5 | 2,8 | −1,1 |
| 2019 | −3,8 | −3,6 | −3,9 |
| 2020 | 0,6 | 3,5 | 1,2 |
| 2021 | 4,9 | 4,4 | 4,9 |

## Por qué R1 no se puede adoptar todavía

1. Es descriptiva en el preregistro: es la mejor de 5 reglas alternativas, elegida tras ver los resultados.
2. Su diferencia frente a R0 no es significativa (t 1,53 en TODOS y 1,21 en LISTA).
3. El Sharpe deflactado de la mejor regla con N=15 es 0,63, lejos de 0,95.
4. El PBO dentro de familia (0,52 de media) dice que, en divisiones aleatorias de la muestra, elegir la mejor de la familia acierta como una moneda. El walk-forward en orden temporal salió bien, pero es una sola trayectoria.
5. Contradice lo que dice JKP con 50 años: la dispersión real dentro de una familia es pequeña (τ ≈ 0,12). O bien en este universo y periodo hay diferencias reales que JKP no recoge, o bien R1 ha tenido suerte.

## Siguiente paso honesto

Confirmar R1 en datos que no se han usado: 2022–2026, con la selección congelada con los datos hasta diciembre de 2021 y reselección anual. Hay que construir el panel de las 42 características para 2022–2026 con las fuentes de p17 (precios HF, EDGAR, composición del S&P 500). Ese mismo panel serviría también de holdout para p32.
