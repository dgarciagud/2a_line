# p42 · Escalera de p39 entrenada con la rentabilidad neutralizada

Preregistro: `results/p42_preregistro.json` (código sin cambios desde la congelación, comprobado por huella). 119 meses OOS, 2017-01..2026-11.

## Decisión: **SE_MANTIENE_P32** (escalón final M0)

| Modelo | IC neutral | t | t del ΔIC frente a M0 | Sharpe L1 neutral | L2 bruto | L3 neto TODOS | L3 neto LISTA | Rotación |
|---|---|---|---|---|---|---|---|---|
| M0 | 0,006 | 0,98 | — | 0,37 | 0,43 | 0,23 | 0,32 | 0,29 |
| M1 | 0,008 | 0,81 | 0,22 | 0,12 | 0,05 | −0,10 | −0,24 | 0,33 |
| M2 | 0,008 | 0,79 | 0,21 | 0,19 | 0,10 | −0,06 | −0,24 | 0,33 |
| M3 | 0,009 | 0,75 | 0,24 | 0,16 | 0,10 | −0,02 | −0,09 | 0,28 |
| M4 | 0,011 | 2,06 | 0,65 | 0,29 | 0,18 | −0,11 | −0,06 | 0,39 |

## Lectura
- El cambio de objetivo sí mejora el IC neutral de los cuatro modelos frente a p39: M1 +0,007 (t 2,34); M2 +0,010 (t 1,89); M3 +0,010 (t 1,79); M4 +0,008 (t 2,20). Son cuatro comparaciones sin corregir.
- Ninguno supera a M0 (t máximo 0,65), así que ninguno sube de escalón.
- LightGBM llega a un IC neutral de 0,011 (t 2,06) y es positivo en 9 de 10 folds, pero es el mejor de cuatro modelos en una muestra ya usada, no supera a M0 y su cartera neta pierde (−0,11; en p39 era 0,08). La regla preregistrada exige mejora sobre M0, no un IC distinto de cero.
- Según el preregistro, se cierra la vía de ponderar los 13 compuestos con modelos en esta muestra. No demuestra que no aporten nada: la potencia era baja.

## IC neutral por fold
| Fold | M0 | M1 | M2 | M3 | M4 |
|---|---|---|---|---|---|
| 2017 | 0,013 | −0,013 | −0,013 | −0,022 | −0,013 |
| 2018 | −0,009 | −0,005 | −0,003 | 0,012 | 0,013 |
| 2019 | −0,026 | −0,009 | −0,021 | −0,021 | 0,004 |
| 2020 | 0,017 | −0,003 | −0,012 | 0,002 | 0,002 |
| 2021 | 0,022 | 0,011 | 0,009 | 0,024 | 0,003 |
| 2022 | 0,016 | 0,002 | 0,006 | −0,005 | 0,003 |
| 2023 | 0,005 | 0,001 | 0,009 | 0,006 | 0,003 |
| 2024 | 0,020 | 0,062 | 0,065 | 0,065 | 0,046 |
| 2025 | −0,012 | 0,009 | 0,010 | 0,010 | 0,028 |
| 2026 | 0,014 | 0,026 | 0,030 | 0,015 | 0,022 |

## Sharpe L1 neutral por fold (sin costes)
| Fold | M0 | M1 | M2 | M3 | M4 |
|---|---|---|---|---|---|
| 2017 | 0,95 | −1,00 | −0,39 | −0,11 | −1,40 |
| 2018 | −0,19 | 0,26 | 0,49 | 0,71 | 0,19 |
| 2019 | −1,79 | 0,11 | −0,19 | −0,19 | 0,34 |
| 2020 | 0,84 | −0,32 | −0,13 | −0,56 | −0,11 |
| 2021 | 1,31 | 0,04 | 0,06 | 0,28 | 0,02 |
| 2022 | 0,52 | −0,22 | −0,26 | 0,01 | 0,19 |
| 2023 | 0,40 | 0,20 | 0,07 | −0,00 | 0,27 |
| 2024 | 1,27 | 1,13 | 1,79 | 1,81 | 2,22 |
| 2025 | −0,67 | 0,53 | 0,28 | 0,60 | 1,14 |
| 2026 | −0,03 | −0,14 | −0,01 | −0,36 | −0,05 |

## Sharpe L3 neto por fold (TODOS)
| Fold | M0 | M1 | M2 | M3 | M4 |
|---|---|---|---|---|---|
| 2017 | 0,86 | −2,46 | −1,75 | −2,24 | −1,72 |
| 2018 | −0,27 | 0,20 | −0,03 | 0,36 | −0,16 |
| 2019 | −1,89 | 0,15 | −0,37 | −0,32 | 0,42 |
| 2020 | 0,13 | −1,02 | −0,92 | −0,58 | −1,26 |
| 2021 | 1,27 | −0,18 | −0,38 | −0,10 | −0,53 |
| 2022 | 0,90 | −0,66 | 0,59 | −0,53 | −0,43 |
| 2023 | 0,37 | −0,02 | 0,16 | 0,47 | 0,41 |
| 2024 | 1,26 | 1,34 | 1,84 | 1,93 | 1,05 |
| 2025 | −0,64 | 0,28 | 0,27 | 0,48 | 0,62 |
| 2026 | −0,81 | −0,24 | −0,30 | −0,68 | −0,13 |

2026 tiene 11 meses. Error típico del Sharpe anual: alrededor de 1.

## Controles
- M0 reproduce la cartera de p39 (1e-16). Correlación M1-M2 0,96 (control >= 0,80).
- El IC neutral mensual de M0 difiere de p41 en 0,0001 como máximo: p41 rellena las betas ausentes con la mediana de todas las filas y p42 solo con las que tienen compuesto.
- PBO con 9 series: 0,53. DSR del mejor (M0) con N = 24: 0,11. Alfa de M0 frente a FF5 + momentum: +0,56 %/año (t 0,72).
