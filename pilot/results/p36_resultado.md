# p36 · Holdout 2022-2026 de R1 y de p32

Preregistro: `results/p36_preregistro.json`. Código: `src/p36_holdout.py`. Validación de la fuente: `p36_validacion_fuente.json`. Datos: `p36_resultado.json`, `p36_series_netas.csv`, `p36_caracteristicas_L0_holdout.csv`.

Periodo: tenencia 2022-01..2026-11 (59 meses), con datos nunca usados antes en el piloto. Los precios vienen de Yahoo (con dividendos y splits) y los fundamentales de SEC EDGAR, con el mismo código point-in-time.

## Decisión preregistrada

| Regla | Criterio | Resultado | Decisión |
|---|---|---|---|
| R1 (la mejor de cada familia, reselección anual) | Sharpe neto TODOS ≥ 0,30 y > R0 | 0,48 frente a 0,22 | **CONFIRMADA** |
| p32 (R0, igual peso) | Sharpe neto TODOS ≥ 0,20 | 0,22 | **CONFIRMADA** (por muy poco) |
| Lectura conjunta | R1 supera además a R0 en LISTA | 0,41 frente a 0,39 | se cumple, pero por solo +0,015 |

## L3 neto 2022-01..2026-11

| Variante | Brazo | Sharpe | t NW | Rent. anual | Vol | Máx. caída | Bruto | Rotación | Dif. vs R0 (t) |
|---|---|---|---|---|---|---|---|---|---|
| R0 = p32 | TODOS | 0,22 | 0,63 | 0,7 % | 3,3 % | −5,2 % | 0,40 | 28 % | — |
| **R1** | TODOS | **0,48** | 1,36 | 1,6 % | 3,3 % | −5,4 % | 0,67 | 31 % | +0,26 (0,80) |
| R1 congelada (selección 2022) | TODOS | 0,35 | 0,93 | 1,2 % | 3,5 % | −6,1 % | 0,53 | 31 % | +0,13 (0,38) |
| R0 = p32 | LISTA | 0,39 | 1,21 | 1,1 % | 2,9 % | −3,6 % | 0,58 | 27 % | — |
| **R1** | LISTA | **0,41** | 1,10 | 1,3 % | 3,1 % | −5,8 % | 0,60 | 30 % | +0,02 (0,12) |
| R1 congelada | LISTA | 0,19 | 0,49 | 0,7 % | 3,4 % | −7,5 % | 0,36 | 30 % | −0,20 (−0,35) |

Rentabilidad neta por año, en %:

| Año | R0 TODOS | R1 TODOS | R0 LISTA | R1 LISTA |
|---|---|---|---|---|
| 2022 | 3,0 | 2,3 | 1,7 | 1,8 |
| 2023 | 1,5 | 1,6 | 1,8 | 1,1 |
| 2024 | 3,7 | 4,6 | 3,7 | 4,3 |
| 2025 | −1,8 | −1,7 | −2,0 | −3,1 |
| 2026 (11 meses) | −2,8 | 1,1 | 0,4 | 2,3 |

L0 bruto (terciles por característica al estilo JKP, ponderados por capitalización): R0 −0,22 y R1 +0,04. El motor propio (100 nombres neutrales a sector y beta) rindió bastante mejor que la versión al estilo JKP.

Selecciones de R1: casi fijas. Solo cambian Quality (gp_at o at_turnover), Investment en 2023 (sale_gr1) y Size en 2025 (ami_126d).

## Lectura

1. **Las dos reglas pasan su criterio preregistrado.** Es la primera vez en el piloto que una cartera de factores supera un holdout limpio. Lo hace con un Sharpe neto de 0,2 a 0,5.
2. **La ventaja de R1 sobre p32 no se ha demostrado.**
   - En TODOS es +0,26 (t 0,80); en LISTA, el brazo limpio y operable, es +0,02.
   - Además depende de detalles: con la selección de 2022 congelada, R1 queda por debajo de p32 en LISTA (0,19 frente a 0,39). Que cambie una o dos características entre gp_at y at_turnover mueve el resultado tanto como toda la diferencia.
   - Lo que sí se confirma es la familia de carteras multitema neutrales a sector y beta. Elegir la mejor característica de cada familia no ha demostrado añadir nada fiable.
3. **El orden de magnitud es modesto.** En la cuenta da un 1–1,6 % neto al año con una volatilidad del 3 %. Para el DARWIN, el motor de Darwinex la reescala a un VaR objetivo (p25). Con un Sharpe real de 0,3–0,5, eso son unos 4–7 % al año a VaR 6,5 %, con caídas del 10–25 %. No llega a los requisitos de DarwinIA GOLD.
4. **2025 fue negativo en todas las variantes**, y 2026 solo es positivo con R1.

## Avisos

- Con 59 meses el error típico del Sharpe es de ~0,45; ninguna diferencia entre variantes es significativa.
- En TODOS faltan las empresas deslistadas (5,6 % de las filas miembro-mes en 2022, 0,5 % en 2026). En la validación de 2019–2021, ese sesgo bajó el Sharpe, no lo subió.
- La lista de Darwinex es la de diciembre de 2026.
- La fuente de precios cambia en 2022; validada en el solapamiento 2019–2021 (correlación mediana de las carteras por característica 0,99).

## Conjunto 2012-2026 (p32 R0, TODOS, neto)

| Tramo | Sharpe |
|---|---|
| 2012-17 | 0,56 |
| 2018-21 | 0,04 |
| 2022-26 (holdout) | 0,22 |

La prima es pequeña, positiva en conjunto e irregular por tramos.
