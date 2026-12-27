# p71 · ¿Qué información más reciente podríamos usar en acciones? (25-12-2026)

Descriptivo. No es una prueba y no suma ensayos: no se ha medido ninguna cartera nuestra. Código: `src/p71_reciente/grupos.py`.

## Antigüedad de lo que ya usamos
- p70 (LightGBM): cuentas anuales renovadas cada julio.
- p32: últimos cuatro trimestres, desde el día siguiente a su presentación en la SEC. 0,35 neto en 2020-07..2026-11: usar cuentas recientes por sí solo no basta. La comparación no es limpia, porque también cambian señales y motor.

## Carteras públicas de OSAP, Sharpe BRUTO, media de cada grupo a igual riesgo
Primera cifra: deciles por capitalización. Segunda: empresas por encima del percentil 20 de la NYSE.

| Grupo (fijado antes de mirar) | 2004-2016 | 2017-2025 | 2023-09..2025-12 |
|---|---|---|---|
| Sorpresas trimestrales | 0,30 / 0,16 | 0,46 / 0,33 | 0,74 / 1,33 |
| Reacción al anuncio | 0,71 / 0,46 | 0,77 / 0,44 | 0,90 / 1,02 |
| Revisiones de analistas | 0,34 / 0,40 | 1,26 / 0,40 | 0,54 / 0,95 |
| Empresas relacionadas | 0,14 / 0,42 | 0,42 / 0,49 | 0,98 / 1,16 |
| Estacionalidad | 0,80 / 1,03 | -0,25 / -0,43 | -0,43 / -1,15 |
| Recompras y emisiones | 0,68 / 0,78 | 0,33 / 0,27 | -0,49 / -0,77 |
| Beneficios anuales (referencia) | 0,51 / 0,58 | 0,59 / 0,61 | 0,33 / -0,01 |

2023-09..2025-12 son 28 meses: error de cada Sharpe de unos 0,65. Son ocho grupos: alguno sale bien por azar. Sin costes ni límites de cartera.

## Estudios
- Bowles, Reed, Ringgenberg y Thornock (borrador de 2019, "Anomaly Time"; leídos resumen, introducción y tablas 3 y 11): nueve anomalías contables, 0,72 % en los 30 días tras la publicación en 2008-2017 (1,08 % antes), un tercio en los cinco primeros días. En las mayores (1998-2016): 0,53 % en 30 días; actualizar a diario en vez de una vez al año, +6,2 puntos anuales (p 0,002). Sin restar costes.
- Lopez-Lira y Tang (versión de octubre de 2025; leídos resultados): titulares leídos con GPT-4, Sharpe de 6,54 (final de 2021) a 1,22 (enero-mayo de 2024), sin costes; el efecto dura dos días; en grandes no hay deriva tras noticias malas.
- Cambios en el texto de los informes anuales: dos réplicas no revisadas en S&P 500 y S&P 100, -0,10 % al mes (t -1,2) y Sharpe -0,15 neto. Solo la sección de riesgos: +0,21 % al mes (t 2,1); tras costes, t 1,3.
- Chen y Welch (2026): unas 200 anomalías en grandes desde 2006, mediana 0,07 % al mes antes de costes y Sharpe 0,11.
- Chen y Pu (enero de 2026): una IA que busca en la web y elige 20 acciones del Russell 1000, Sharpe 2,43 en nueve meses. Preliminar; no se puede reconstruir hacia atrás.

## Ya probado aquí, sin éxito suficiente
Deriva tras resultados en grandes desde 2012 (p26: Sharpe bruto 0,00); noticias sobre beneficios y analistas en datos académicos hasta 2011 (p56, p57); posiciones cortas (p64); compras de directivos (p47).

## Sin probar y gratuito
1. Cambios en las cuentas trimestrales, comprando en los días siguientes a su publicación. Hay datos de la SEC desde 2009. Riesgo: el comunicado de resultados suele salir antes que el informe con las cuentas, y p26 no encontró deriva.
2. Empresas relacionadas (clientes, proveedores, competidores). Hay que construir los enlaces a partir de los informes anuales.
3. Texto de la sección de riesgos de los informes anuales. Evidencia débil en grandes.
