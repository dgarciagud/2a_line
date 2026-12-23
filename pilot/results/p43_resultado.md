# p43 · Importancia MDA de los 13 compuestos en M0-M4 (modelos de p42)

Diagnóstico descriptivo, posterior a los resultados; no cambia ninguna decisión. Código: `src/p43_mda.py`.
MDA = caída del IC neutral mensual fuera de muestra al barajar un compuesto dentro de cada fecha (20 permutaciones), sin reentrenar.
Milésimas de IC. Positivo: ayudaba; negativo: restaba. **Negrita**: q < 0,10 con Benjamini-Hochberg sobre las 195 celdas de los tres trienios (13 compuestos x 5 modelos x 3).
Cada año usa su propio modelo del walk-forward. Los t son NW(6) con 36 meses y tienden a rechazar de más; con 11 meses (2026) no son fiables.
Profitability y Quality correlacionan 0,68 y se tapan entre sí: se da también su MDA conjunto, fuera de BH. El siguiente par más correlacionado es 0,32.
El IC está neutralizado por sector y beta: en Low Risk solo cuenta lo que no es beta.

## 2017-2019
| Compuesto | M0 | M1 | M2 | M3 | M4 |
|---|---|---|---|---|---|
| Value | −8,6 | −12,6 | −13,6 | −9,8 | −6,2 |
| Profitability | 2,9 | **−5,3** | **−6,4** | −3,4 | −3,0 |
| Quality | 3,7 | −1,0 | −0,0 | −1,3 | 2,3 |
| Profitability+Quality | 6,3 | −6,1 | −6,0 | −4,4 | −0,7 |
| Profit Growth | −0,2 | 2,9 | 3,3 | 2,7 | 0,3 |
| Momentum | 1,7 | −0,3 | 1,5 | 2,7 | −0,7 |
| Investment | **−8,7** | **−7,7** | −5,2 | −8,0 | 3,2 |
| Debt Issuance | −5,5 | −4,3 | −7,2 | −6,1 | 0,4 |
| Accruals | −3,9 | 1,3 | −0,1 | −0,5 | 3,1 |
| Low Leverage | 4,7 | −4,0 | −3,9 | −5,2 | 0,1 |
| Low Risk | 5,6 | 13,2 | 9,5 | 8,4 | 6,2 |
| Seasonality | 2,0 | 0,5 | 0,4 | 0,7 | 0,1 |
| Short-Term Reversal | 4,6 | 2,5 | 2,0 | 2,2 | 0,2 |
| Size | **−10,2** | 2,0 | 2,5 | 4,2 | 2,4 |
| *IC neutral del modelo* | −7,2 | −9,0 | −12,5 | −10,6 | 1,3 |

## 2020-2022
| Compuesto | M0 | M1 | M2 | M3 | M4 |
|---|---|---|---|---|---|
| Value | −0,2 | −4,2 | −3,6 | −2,5 | −3,8 |
| Profitability | 4,5 | −0,3 | −2,4 | 6,0 | 2,3 |
| Quality | 0,4 | 0,3 | 2,0 | 0,7 | 6,0 |
| Profitability+Quality | 6,3 | −0,2 | 0,1 | 7,4 | 5,6 |
| Profit Growth | 1,6 | 1,1 | 2,9 | 2,5 | −0,1 |
| Momentum | −2,8 | 0,0 | −2,2 | −1,2 | 0,8 |
| Investment | 2,5 | −0,2 | −0,1 | −0,9 | −2,3 |
| Debt Issuance | −3,1 | −0,4 | −0,9 | −0,3 | −3,4 |
| Accruals | −1,0 | 0,1 | 0,3 | 0,1 | 3,4 |
| Low Leverage | 2,7 | −3,9 | −4,7 | −3,5 | 1,6 |
| Low Risk | 4,2 | 12,6 | 11,0 | 8,8 | 7,2 |
| Seasonality | −2,1 | −1,4 | −3,4 | −1,2 | −1,1 |
| Short-Term Reversal | −1,5 | −0,2 | −1,1 | −0,7 | 1,7 |
| Size | 0,3 | −2,0 | −1,0 | −1,1 | −4,5 |
| *IC neutral del modelo* | 18,1 | 3,3 | 0,9 | 7,2 | 2,6 |

## 2023-2025
| Compuesto | M0 | M1 | M2 | M3 | M4 |
|---|---|---|---|---|---|
| Value | 2,2 | 0,9 | 3,9 | 0,8 | 3,7 |
| Profitability | 1,6 | 3,1 | 2,1 | 1,6 | 4,2 |
| Quality | 2,3 | 0,9 | 0,3 | 0,2 | 3,3 |
| Profitability+Quality | 3,4 | 1,9 | 1,7 | 2,2 | 8,4 |
| Profit Growth | 0,2 | 1,1 | 1,5 | 1,7 | −0,2 |
| Momentum | 6,4 | 5,0 | 3,2 | 3,5 | 2,1 |
| Investment | −7,0 | −1,4 | −0,6 | −0,6 | 0,8 |
| Debt Issuance | 3,3 | 0,3 | 1,8 | 1,2 | **6,0** |
| Accruals | −0,4 | −1,5 | 0,1 | −0,7 | 3,2 |
| Low Leverage | 1,1 | −0,2 | 0,4 | 0,2 | 2,4 |
| Low Risk | −0,4 | 4,8 | 5,4 | 6,1 | 4,1 |
| Seasonality | 2,9 | −0,9 | 1,9 | 1,3 | 0,9 |
| Short-Term Reversal | −2,5 | −3,7 | −3,1 | −2,1 | 0,9 |
| Size | **−12,3** | **18,6** | **16,0** | **16,1** | 4,8 |
| *IC neutral del modelo* | 4,1 | 24,1 | 28,1 | 27,1 | 25,6 |

## 2026 (11 meses)
| Compuesto | M0 | M1 | M2 | M3 | M4 |
|---|---|---|---|---|---|
| Value | 8,7 | 6,7 | 12,7 | 1,0 | 9,4 |
| Profitability | −2,6 | −1,6 | −1,4 | −1,6 | −6,8 |
| Quality | −10,5 | 1,1 | −0,5 | −4,1 | −2,7 |
| Profitability+Quality | −12,2 | −0,7 | −1,8 | −5,3 | −4,1 |
| Profit Growth | 0,2 | 2,0 | 1,4 | 3,3 | 2,3 |
| Momentum | 11,5 | 11,9 | 12,3 | 15,4 | 6,7 |
| Investment | 1,0 | 0,7 | 1,8 | 1,1 | 9,1 |
| Debt Issuance | −3,0 | −0,8 | −1,6 | −1,0 | 1,0 |
| Accruals | 0,2 | 0,9 | −0,0 | 0,2 | 2,8 |
| Low Leverage | −6,2 | 0,1 | 0,3 | 0,1 | 4,8 |
| Low Risk | 5,0 | 9,0 | 8,6 | 7,5 | 6,6 |
| Seasonality | 1,5 | 1,3 | 3,1 | 1,3 | 4,8 |
| Short-Term Reversal | 6,1 | 3,0 | 3,0 | 2,8 | 3,3 |
| Size | 1,9 | −0,7 | 1,6 | 1,1 | −4,3 |
| *IC neutral del modelo* | 13,6 | 26,3 | 30,5 | 14,9 | 21,8 |

## 2017-2026
| Compuesto | M0 | M1 | M2 | M3 | M4 |
|---|---|---|---|---|---|
| Value | −1,2 | −4,2 | −2,8 | −3,4 | −1,0 |
| Profitability | 2,5 | −0,9 | −2,2 | 1,2 | 0,4 |
| Quality | 0,9 | 0,1 | 0,6 | −0,5 | 3,3 |
| Profitability+Quality | 3,7 | −1,4 | −1,4 | 1,1 | 3,6 |
| Profit Growth | 0,5 | 1,7 | 2,5 | 2,4 | 0,2 |
| Momentum | 2,7 | 2,5 | 1,9 | 2,9 | 1,3 |
| Investment | −3,9 | −2,7 | −1,6 | −2,7 | 1,3 |
| Debt Issuance | −1,9 | −1,4 | −2,1 | −1,6 | 1,0 |
| Accruals | −1,6 | 0,0 | 0,1 | −0,3 | 3,2 |
| Low Leverage | 2,0 | −2,4 | −2,4 | −2,5 | 1,7 |
| Low Risk | 3,3 | 10,1 | 8,6 | 7,7 | 5,9 |
| Seasonality | 1,0 | −0,4 | −0,0 | 0,3 | 0,4 |
| Short-Term Reversal | 0,8 | −0,1 | −0,4 | 0,1 | 1,2 |
| Size | −6,5 | 5,5 | 5,4 | 5,9 | 0,4 |
| *IC neutral del modelo* | 5,8 | 8,0 | 7,8 | 8,5 | 10,9 |

## Lectura
- La importancia no es estable: la correlación de rangos entre trienios consecutivos va de -0,47 a 0,54.
- Low Risk es el compuesto del que más dependen los modelos aprendidos, con MDA positivo en los tres trienios en M1-M4, pero ninguna de esas celdas pasa BH.
- Size resta en M0 (apuesta por pequeñas) en 2017-2019 y 2023-2025, y es lo que más aporta a M1-M3 en 2023-2025 (coeficiente negativo desde 2018: apuestan por grandes).
- Investment resta en M0, M1 y M3 en 2017-2019. Quitar Size o Investment de M0 a la vista de esto sería seleccionar mirando el resultado.

Ficheros: `p43_mda_mensual.csv`, `p43_mda_trienios.csv` (MDA, t, q, uso), `p43_resultado.json`.
