# p26 · Componente de horizonte corto: resultado

Preregistro: p26_preregistro.json y p26_plan_horizonte_corto.md (16-12-2026). Script: src/p26_horizonte_corto.py. Ejecutado el 18-12-2026.

Datos:
- universo: miembros del S&P 500 del día que están en la lista de Darwinex (370 valores de media);
- 30.309 anuncios de resultados (8-K 2.02);
- precios diarios HF 2011-2026 y SPY de Yahoo.

## Resultado neto (todas las pruebas preregistradas)

| Prueba | Sharpe 2012-2019 | Sharpe 2020-2026 | t NW(6) 2020-2026 | Coste anual |
|---|---|---|---|---|
| S1 deriva tras resultados, cierre t+1, 6 pb (decide) | −0,93 | −0,42 | −1,37 | 1,5 % |
| S1, cierre t+1, 10 pb | −1,21 | −0,67 | −2,17 | 2,1 % |
| S1, apertura t+1, 6 pb | −0,80 | −0,38 | −1,35 | 1,5 % |
| S2 reversión semanal residual, cierre t+1, 6 pb (decide) | −2,55 | −1,67 | −3,86 | 8,4 % |
| S2, cierre t+1, 10 pb | −3,91 | −2,54 | −5,84 | 11,7 % |
| S2, apertura t+1, 6 pb | −2,51 | −1,09 | −2,80 | 8,4 % |
| Combinación v4 + S1 + S2 (pesos de riesgo fijados en 2012-2019) | −2,20 | −0,94 | −2,70 | — |
| Referencia: v4 sola (mismos meses) | 0,20 | 0,31 | 0,65 | — |

- Correlación mensual con la v4 en 2020-2026: S1 −0,02 y S2 −0,04.
- DSR de S1, S2 y la combinación en validación, tanto con N = 5 como con N = 100: < 0,001.

## Bruto (descriptivo, no es una prueba)

| Señal | Sharpe bruto 2012-2026 | 2012-2019 | 2020-2026 | Rotación |
|---|---|---|---|---|
| S1, cierre | 0,00 | −0,14 | 0,12 | 3 % del bruto al día |
| S2, cierre | 0,65 | 1,26 | 0,23 | unas 0,8 veces el bruto a la semana |
| S2, apertura | 0,94 | 1,15 | 0,80 | igual |

- **S1:** la deriva tras resultados no existe en bruto en estas empresas grandes desde 2012, y los costes la vuelven negativa.
- **S2:** la reversión semanal sí existe en bruto, pero cuesta unas 4 veces lo que rinde.

## Contraste de supervivencia (AlgoSeek 2017-04 a 2021-12, mismo método sin z de la v4)

| Señal | Sharpe con todos los miembros | Sharpe con la lista Darwinex | Diferencia | t de la diferencia |
|---|---|---|---|---|
| S1 | −1,77 | −1,44 | +0,33 | 0,82 |
| S2 | −0,61 | −0,32 | +0,29 | 2,72 |

La lista de supervivientes mejora las dos señales. En S2 la diferencia es significativa (+1,7 % al año) y en S1 supera el umbral preregistrado de 0,3.

## Decisión según la regla preregistrada

Ninguna señal pasa. El criterio era Sharpe neto de 2020-2026 de al menos 0,6, t de al menos 2 y correlación con la v4 menor de 0,5. S1 y S2 se descartan y, según el preregistro, no se reajustan. La combinación empeora a la v4 sola.

Observación para el futuro, que no es un resultado: la reversión de S2 tiene un bruto real pero no es operable con rotación semanal. Cualquier versión de baja rotación sería una prueba nueva y tendría que preregistrarse aparte. La muestra de 2012-2026 ya se ha mirado para esta señal.

## Desviaciones y límites

- Cuatro empresas de la lista Darwinex que fueron miembros desde 2011 (FHN, ITT, SLM y THC) no tienen el fichero de submissions en el piloto, así que S1 no tiene anuncios suyos.
- El coste se calcula con el precio ajustado por splits en lugar del precio real. Esto es conservador para los valores que se dividieron después.
- Los precios HF no incluyen dividendos; el SPY de la cobertura sí.
- En la primera ejecución, la serie mensual de la v4 de la combinación tenía meses mal alineados. Se corrigió (señal de fin de mes → retorno del mes siguiente) antes de redactar este informe. Las cifras de S1 y S2 no cambian.
