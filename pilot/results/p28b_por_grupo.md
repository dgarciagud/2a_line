# p28b · Descomposición de B por señal y grupo industrial (exploratorio, no preregistrado)

Script: `src/p28b_por_grupo.py`. Datos: `p28b_por_grupo.csv`, `p28b_series_por_grupo.csv`.

## Método

- Cartera larga-corta dentro de cada grupo, con pesos proporcionales a la señal limpia de p28 (100 % largo y 100 % corto).
- Ejecución al cierre siguiente a la fecha de señal; mensual de 2012 a 2026.
- Cubierta de beta con el SPY. Rentabilidad **bruta, sin costes**; la rotación ronda el 40 % mensual.
- No usa el motor de la v4. La muestra solo tiene supervivientes (lista Darwinex).

## Resultados por grupo (compuesto del grupo)

| Grupo | Señales | Valores medios | Sharpe 2012-19 | Sharpe 2020-26 | Sharpe total | t NW(6) |
|---|---|---|---|---|---|---|
| Farmacéuticas y biotecnología | Capital de I+D / capitalización | 33 | 1,07 | 0,23 | 0,70 | 2,49 |
| Software y servicios | Ingreso diferido + emisión neta | 45 | 0,78 | 0,47 | 0,61 | 2,79 |
| Distribución y retail discrecional | Inventario frente a ventas | 19 | 0,57 | 0,33 | 0,41 | 1,56 |
| Semiconductores | Inventario frente a ventas | 23 | 0,13 | 0,43 | 0,25 | 0,86 |
| Bienes de capital | Inventario + cartera de pedidos | 63 | −0,08 | 0,61 | 0,23 | 1,03 |
| Bienes duraderos y confección | Inventario frente a ventas | 15 | 0,50 | −0,38 | 0,08 | 0,29 |
| Bancos | Crecimiento de préstamos | 15 | −0,46 | 0,35 | 0,05 | 0,18 |
| Equipos y servicios sanitarios | Capital de I+D / capitalización | 26 | 0,35 | −0,41 | −0,01 | −0,03 |
| Hardware | Inventario frente a ventas | 21 | −0,25 | 0,05 | −0,11 | −0,40 |

## Señales sueltas dentro de los grupos con más de una

- **Software:** el ingreso diferido da 0,58 (t 2,03); la emisión neta, −0,03. Todo viene del ingreso diferido.
- **Bienes de capital:** la cartera de pedidos da 0,80 (desde mayo de 2019, t 1,84); el inventario, −0,10.

## Advertencias

1. Es una selección a posteriori entre 13 combinaciones de señal y grupo: el mejor resultado está inflado por elección. Con 13 pruebas, una t de 2,8 queda en el límite de lo significativo.
2. No incluye costes; con rotación del 40 % mensual restarían del orden de 0,5 a 1 punto al año.
3. Es la muestra de supervivientes. En AlgoSeek, B entera perdía 0,63 de Sharpe al incluir las empresas que salieron del índice; no se ha medido grupo a grupo.
4. Los grupos de menos de 20 valores (bancos, bienes duraderos, retail) son muy ruidosos.
