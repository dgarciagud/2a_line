# p38 · ¿Ayuda la amplitud? Multitema de OSAP en grandes empresas (2000-2025) según cuántas señales entran

Preregistro: `results/p38_preregistro.json` (hechos previos en `p38_hechos_previos.json`). Código: `src/p38_amplitud.py`. Datos: `p38_resultado.json`, `p38_series.csv`.

## Decisión preregistrada: **AMPLITUD_NO_AYUDA**, pero la regla estaba mal planteada

La regla pedía una t ≥ 2 en la diferencia de rentabilidad mensual B − A. Da −0,17, así que formalmente la amplitud no ayuda.

Esa prueba no mide lo que se quería medir. A y B tienen volatilidades muy distintas (4,9 % frente a 2,7 %). B mejora el Sharpe bajando el riesgo con la misma rentabilidad (2,5 % frente a 2,6 %), y una diferencia de rentabilidades sin ajustar por riesgo no lo detecta. Es un error mío en el diseño del preregistro. La decisión formal se mantiene tal como estaba escrita, pero los contrastes correctos (abajo, calculados después y por tanto no preregistrados) dicen lo contrario.

## Conjuntos (brutos, fuera de muestra 2000-01..2025-12, 312 meses)

| Conjunto | Señales | Sharpe | Rent. anual | Vol | 2000-12 | 2013-25 |
|---|---|---|---|---|---|---|
| A (las que ya construimos) | 29 | 0,53 | 2,6 % | 4,9 % | 0,52 | 0,71 |
| B (construibles) | 139 | 0,92 | 2,5 % | 2,7 % | 1,01 | 0,86 |
| C (todas, = S0 de p37) | 212 | 1,00 | 2,6 % | 2,6 % | 0,91 | 1,23 |
| A, solo lentas | 20 | 0,52 | 3,1 % | 6,0 % | 0,51 | 0,67 |
| B, solo lentas | 84 | 0,64 | 2,8 % | 4,4 % | 0,60 | 0,91 |
| C, solo lentas | 102 | 0,63 | 2,7 % | 4,4 % | 0,59 | 0,95 |

## Contrastes adecuados para una diferencia de Sharpe (no preregistrados)

| Comparación | Dif. Sharpe | Memmel z | Dif. con vol igualada (t NW) | Alfa sobre el menor (t NW) |
|---|---|---|---|---|
| B frente a A | +0,39 | 2,05 | +1,9 %/año (2,43) | +1,7 %/año (3,41) |
| C frente a B | +0,07 | 0,81 | +0,2 %/año (0,85) | +0,4 %/año (1,76) |
| C frente a A | +0,47 | 2,29 | +2,3 %/año (2,83) | +1,9 %/año (3,85) |
| B frente a A, solo lentas | +0,12 | 1,69 | +0,7 %/año (1,70) | +0,7 %/año (2,28) |

## Curva: Sharpe según el número de señales (1.000 sorteos de B)

| N | 10 | 20 | 29 | 40 | 60 | 80 | 100 | 120 | 139 (todas) |
|---|---|---|---|---|---|---|---|---|---|
| Mediana | 0,37 | 0,47 | 0,54 | 0,61 | 0,71 | 0,78 | 0,85 | 0,89 | 0,92 |
| p10–p90 | 0,13–0,59 | 0,28–0,68 | 0,36–0,75 | 0,44–0,81 | 0,55–0,89 | 0,64–0,93 | 0,72–0,95 | 0,80–0,96 | — |

A (0,53) está justo en la mediana de N = 29: las señales que eligió Muse1 son típicas, ni mejores ni peores que 29 tomadas al azar.

## Lectura

1. **La amplitud sí ayuda en bruto, y bastante.** Pasar de 29 a 139 señales construibles sube el Sharpe de 0,53 a 0,92 al reducir la volatilidad, con un alfa de B sobre A de +1,7 %/año (t 3,4). La curva sigue subiendo hasta 120–139, aunque cada vez menos.
2. **Las señales que no podemos construir apenas añaden** (C frente a B: +0,07, no significativo). Lo construible recoge casi todo el beneficio.
3. **Gran parte de la ganancia viene de señales de rotación alta.** Con solo las lentas, la mejora baja a +0,12 (alfa t 2,3; Memmel z 1,7). Con costes, la ganancia neta probablemente queda entre ambas cifras, más cerca de la de las lentas.
4. **Encaja con p37:** lo que mejora el multitema no es elegir mejor dentro de cada familia, sino promediar muchas señales distintas.

## Avisos

- Es una conclusión a posteriori: la regla preregistrada no la confirma. Hay que tratarla como un indicio fuerte, no como un resultado confirmado.
- Las rentabilidades son brutas y el universo es el de OSAP (grandes empresas de NYSE, AMEX y Nasdaq), no el S&P 500 ni nuestro motor.
- En nuestro panel, cada señal construida con XBRL será más ruidosa que la de OSAP (Compustat). La ganancia real sería menor.
