# p34 · Multitema de p32 con los temas limpios de momentum y reversión

Preregistro: `results/p34_preregistro.json`. Código: `src/p34_limpia.py`. Datos: `p34_resultado.json`, `p34_series_netas.csv`, `p34_comprobacion_senales.json`.

## Decisión preregistrada: **SE_MANTIENE_P32**

La variante principal C2 (11 temas limpios, sin los temas Momentum ni Reversión a corto) da un Sharpe neto de **0,17** en TODOS, frente a **0,33** de p32. La regla exigía al menos 0,43.

## Resultados (Sharpe neto, 119 meses, 2012-02..2021-12)

| Variante | TODOS | t NW | Bruto | 2012-17 | 2018-21 | Rotación/mes | Coste/año | Dif. vs V0 (t) | LISTA |
|---|---|---|---|---|---|---|---|---|---|
| V0 = p32 | 0,33 | 1,27 | 0,60 | 0,56 | 0,04 | 29 % | 0,74 % | — | 0,12 |
| **C2 principal** | **0,17** | 0,55 | 0,37 | 0,32 | −0,06 | 21 % | 0,53 % | −0,16 (−0,79) | −0,05 |
| C1 (11 limpios + Mom y STR) | 0,29 | 1,07 | 0,55 | 0,42 | 0,08 | 28 % | 0,71 % | −0,04 (−0,56) | 0,00 |
| C3 (C2 + rotación de p33 V1) | 0,29 | 1,04 | 0,39 | 0,53 | −0,05 | 11 % | 0,29 % | −0,04 (−0,13) | 0,00 |

- La rentabilidad neta de V0 es del 0,9 % anual con una volatilidad del 2,8 %, con un bruto del 100 % (50 % largo y 50 % corto). Ninguna variante la supera.
- Todas las variantes empeoran a p32 en los dos subperiodos y en los dos brazos. Solo C1 sube en 2018–2021 (0,08 frente a 0,04), y la diferencia es ruido.
- Sharpe deflactado de la mejor variante (V0, con N=10): 0,30.

## Qué exposición se quitó (regresión de las series netas sobre las series L0 de p32)

| Variante | Alfa anual | Beta a Momentum L0 | Beta a STR L0 |
|---|---|---|---|
| V0 | 0,88 % | +0,14 | +0,05 |
| C2 | 0,60 % | −0,04 | −0,17 |
| C1 | 0,80 % | +0,12 | −0,01 |

- C2 sí elimina el momentum, pero queda con una beta negativa a la cartera de reversión (−0,17). Al quitar la reversión de los temas, la cartera acaba sesgada hacia los ganadores del último mes, que luego revierten. Limpiar la señal no limpia por completo la cartera.
- El alfa que queda tras controlar por las dos series también baja (de 0,88 % a 0,60 %). Lo que se quita no era solo exposición a momentum y reversión.

## Lectura

1. Se confirma lo previsto en el preregistro. La prima de p32 no venía de momentum ni reversión escondidos en los demás temas. Limpiarlos resta, sobre todo porque se pierde el tema de reversión (STR), que en p32 aportaba (Sharpe 0,29 en L0).
2. C1, que deja la señal casi igual (correlación 0,99), pierde 0,04. Es el tamaño del ruido de pequeños cambios en la señal.
3. Con la rotación lenta, C3 recupera casi todo en costes (0,29 % al año), pero no supera a p32 ni a p33 V1 (0,36).
4. Es la cuarta limpieza que no mejora: v4, p22, p28 y ahora p34. En este universo y con estos datos, la limpieza de factores no es una palanca útil.

## Avisos

- Es la prueba 8 a 10 sobre la misma muestra. El error típico del Sharpe es de ~0,32, así que ninguna diferencia de esta tabla es significativa (todas tienen t < 2).
- p32 sigue siendo el componente candidato, con un Sharpe neto de 0,33 (t 1,27). Es débil y está concentrado en 2012–2017: en 2018–2021 queda en 0,04 y en la lista de Darwinex en 0,12.
