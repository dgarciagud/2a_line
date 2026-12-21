# p28 · Neutralidad por grupo industrial y señales sectoriales: resultado

Preregistro: p28_preregistro.json, congelado el 19-12-2026 antes de calcular, con la limpieza y el spanning añadidos antes de lanzar. Script: src/p28_sectorial.py. Motor de la réplica v4 sin modificar. La v4 rehecha reproduce la réplica (Sharpe 0,2375).

## Resultados netos

| Prueba | Sharpe 2012-2019 | Sharpe 2020-2026 | t NW(6) 2020-2026 | Caída máx. 2020-2026 | Criterio | ¿Pasa? |
|---|---|---|---|---|---|---|
| v4 (referencia) | 0,18 | 0,29 | 0,62 | −12,7 % | — | — |
| A · v4 neutral por grupo industrial | 0,11 | 0,28 | 0,61 | −12,3 % | +0,2 de Sharpe frente a la v4 y t ≥ 2 | **No** (−0,01; t −0,31) |
| B · señales sectoriales limpias | 1,03 | 0,61 | 1,99 | −5,2 % | Sharpe ≥ 0,6, t ≥ 2, correlación < 0,5 | **No** (t 1,99) |
| C · v4 + B (48 % B) | 0,84 | 0,57 | 1,20 | −8,3 % | +0,2 de Sharpe frente a la v4 | Nominalmente sí (+0,28, pero t de la diferencia 0,18) |

Datos de B:
- unos 263 valores con señal (cerca de 99 largos y 99 cortos);
- rotación del 18 % al mes y coste del 0,45 % al año;
- correlación con la v4 de −0,06.

DSR en validación: B 0,78 con N = 3 y 0,18 con N = 100; C 0,75 y 0,15; A 0,46 y 0,04.

## Spanning de B (secundario)

| Periodo | Alfa anual | t del alfa | Cargas significativas | R² |
|---|---|---|---|---|
| 2012-2026 | 2,2 % | 3,29 | beta baja −0,91 (t −2,3) | 0,06 |
| 2020-2026 | 2,1 % | 2,03 | beta baja −1,57 (t −3,3) | 0,12 |

B no es momentum, ni reversión, ni valor, ni la v4: no carga en ninguno de ellos. Su única exposición clara es negativa al factor de beta baja, es decir, tiende a comprar valores de beta alta dentro de cada grupo.

## Contraste de supervivencia (AlgoSeek 2018-2021, grupos asignados por SIC)

| | Sharpe neto | Valores activos |
|---|---|---|
| Todos los miembros del S&P 500 | −0,58 | 179 |
| Solo la lista Darwinex (supervivientes) | 0,04 | 145 |
| Diferencia (lista − todos) | **+0,63** (t 2,61) | |

Como referencia, B en la serie principal en esos mismos meses (2018-02 a 2021-12) da 0,46.

El umbral preregistrado era una diferencia de 0,3. **B se descarta también por supervivencia.** Al incluir las empresas que después salieron del índice, B pasa de ganar a perder. Hay además una diferencia de método (grupos SIC y solo el S&P 500) que baja B de 0,46 a 0,04 en el brazo de la lista Darwinex.

## Decisión según el preregistro

- **A** se descarta: neutralizar por grupo industrial no mejora la v4 (correlación 0,97 con la v4).
- **B** se descarta por dos motivos: t de 1,99 frente al mínimo de 2, y una diferencia de supervivencia de +0,63 frente al máximo de 0,3.
- **C** cumple su criterio nominal (+0,28 de Sharpe), pero su mejora viene entera de B, que no supera el contraste de supervivencia, y la diferencia frente a la v4 no es significativa (t 0,18). No se adopta.

Por regla, nada se reajusta.

## Lectura

Es el resultado más prometedor del proyecto en la muestra con supervivientes:
- Sharpe de 0,81 en 2012-2026;
- alfa frente a factores conocidos con t de 3,3;
- sin correlación con la v4.

Pero el contraste con datos que incluyen las empresas que salieron indica que buena parte de esa ventaja sale de usar la lista de supervivientes de hoy. Las señales de deterioro fundamental (inventario, préstamos, I+D) son justo las más expuestas a ese sesgo: las empresas que acaban mal desaparecen de la muestra.

Con datos gratuitos sin empresas deslistadas para 2012-2026, esta línea no se puede validar mejor en el pasado. La única prueba limpia sería en tiempo real: seguir B en papel desde 2027 sin tocarla.

## Límites

- El contraste de supervivencia cubre solo 47 meses y solo el S&P 500, con grupos por SIC en lugar de GICS.
- La cartera de pedidos solo existe desde 2019, y los bancos son 20.
- No se han hecho los controles de placebo (señal al azar o futuro conocido) para B porque se descarta igualmente. Si se quisiera seguir B en papel, habría que hacerlos antes.
