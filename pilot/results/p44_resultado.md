# p44 · Control de la capitalización y efecto en p32

Corrección de datos, no prueba de estrategia: las reglas de p32 y el motor no cambian. Código: `src/p44_control_cap.py`, `src/p44_efecto.py`.
Los paneles y resultados congelados de p32-p43 no se han modificado; el panel corregido está en `data/processed/p44/`.
La regla se afinó mirando la lista de correcciones, nunca la rentabilidad: el backtest se ejecutó una sola vez, con la regla ya cerrada.

## Errores encontrados: 344 filas de 85.625 (0,40 %), 65 pares empresa-tramo; 139 con un factor mayor de 100
1. **Unidades o clase equivocadas** en la media ponderada de acciones: COP, PKG, GRMN, ORCL (miles o millones); BRKB (acciones equivalentes de clase A).
2. **Split aplicado dos veces**: recuentos presentados tras el split con fecha de cierre anterior (GOOGL x20, MA x10, NFLX x7).
3. **Fallo propio** en `p3_fundamentals.shares_series`: suma portadas de presentaciones distintas del mismo día (SMCI y TRMB x3, AMD y BSX x2). Sigue ahí para no alterar lo congelado; `p44_control_cap.recuentos` lo corrige.
4. **Erratas en la portada**: HPQ y NTAP, divididas por 10.

62 filas quedan sin capitalización (58 de BRKB, 4 de UA) porque ningún recuento era fiable. Lista completa: `results/p44_correcciones_factor.csv` (factor de corrección; las capitalizaciones no se publican porque derivan de precios de terceros).

## Efecto en p32 (2012-02..2026-11, 178 meses)
| | TODOS original | TODOS corregida | LISTA original | LISTA corregida |
|---|---|---|---|---|
| Sharpe L1 | 0,10 | 0,09 | −0,05 | −0,04 |
| Sharpe L2 | 0,52 | 0,53 | 0,44 | 0,44 |
| **Sharpe L3 neto** | **0,29** | **0,29** | **0,22** | **0,22** |
| L3 2012-02..2018-01 | 0,56 | 0,54 | 0,11 | 0,12 |
| L3 2018-02..2021-12 | 0,04 | −0,01 | 0,13 | 0,11 |
| L3 2022-01..2026-11 | 0,22 | 0,29 | 0,41 | 0,42 |
| Caída máxima | −5,2 % | −5,2 % | −5,4 % | −5,8 % |

- Diferencia neta: +0,003 %/año en TODOS (t 0,06) y +0,004 % en LISTA (t 0,07). Correlación mensual 0,998 y 0,997. Mayor diferencia en un mes: 0,20 % y 0,26 %.
- La versión original reproduce p40 (1e-16).
- En las filas corregidas el compuesto cambia 0,88 desviaciones de media: importa para esas acciones, no para el conjunto.

## Límites
- No detecta errores menores de x1,25 ni una empresa mal medida siempre por un factor moderado.
- p39-p43 usaron el dato original; no se han repetido. Con este efecto no se espera que cambien sus decisiones, pero no está comprobado.

**Decisión (2026-12-23):** el dato corregido pasa a ser la referencia de p32. Punto de entrada: `src/p32_referencia.py`; cifras y huellas: `results/p32_referencia.json`. Los resultados p32-p43 conservan el dato original.
