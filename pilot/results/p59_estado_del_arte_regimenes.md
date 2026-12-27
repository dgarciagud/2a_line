# Estado del arte: factores contables, regímenes y otras primas (24-12-2026)

Leído en el texto: Chen-Welch, Ilmanen y otros, Chen-Pelger-Zhu (tabla IV y figura 6), Shu-Mulvey (resumen y tabla 8). El resto, solo resúmenes o fragmentos.

| Tema | Fuente | Qué dice | Límite |
|---|---|---|---|
| Factores publicados | Chen y Welch 2026, arXiv 2607.06502 (borrador) | Mediana de unas 200 anomalías: 48 pb/mes hasta 2005 con todas; 7 pb desde 2006 en el 90 % de la capitalización, Sharpe 0,11, antes de costes. Rentabilidad operativa 25 pb, la única categoría sana; momentum 5, valor -4 | Tras corregir la suerte, la mejor queda en 6 pb. Cada anomalía por separado |
| Regímenes macro | Ilmanen y otros, "A Century of Evidence" | Coeficientes macro no significativos y con signo cambiante. En el mejor caso (con datos futuros) el Sharpe sube de 1,46 a 1,73 y un coste de 7,3 pb por dólar lo anula | Varias clases de activo, largo-corto |
| Macro en ML | Chen, Pelger, Zhu, arXiv 1904.00745 | Quitar la macro baja el Sharpe alrededor de un 10 %; meter toda la macro sin filtrar empeora. En las 550 mayores, 0,9 anual (0,26 mensual), sin costes | Hasta 2016; sin costes |
| Regímenes por factor | Shu y Mulvey, arXiv 2410.14841 | Ratio de información frente al mercado de 0,05 a 0,4 con 5 pb | Solo largo, seis índices, hiperparámetros ajustados con la propia estrategia |
| Gestión por volatilidad | Cederburg y otros (JFE 2020) / DeMiguel y otros (JF 2024) | No mejora en 103 estrategias sueltas / sí en una cartera multifactor: Sharpe neto +13 % | Una réplica de máster no lo confirma neto de costes |
| Otras clases de activo | Baltussen y otros (JFE 2021); Ilmanen y otros | Primas presentes en más de un siglo; valor, momentum, carry y defensivo en seis clases: 1,46 bruto | Usan cortos, futuros y apalancamiento: no trasladable a esta cuenta |
| Interacción entre características | Medhat y Schmeling | Momentum de un mes en acciones de mucha rotación, más fuerte en las mayores; reversión en las de poca | Solo resumen; no probado por nosotros como tal |

# Segunda parte: ¿qué funciona en los últimos años? (25-12-2026, descriptivo, bruto salvo los fondos)

Código: `src/p60_factores_recientes.py`, `src/p60_fondos_y_jkp.py`, `src/p60_p32_vs_fondos.py`. No es una prueba de estrategia y no cambia p32.

- **Temas JKP, media de megacaps y grandes, 2021-2025 (error 0,45):** emisión de deuda 1,10; crecimiento del beneficio 0,79; rentabilidad 0,76; valor 0,71; inversión 0,61; momentum 0,52; estacionalidad 0,50; calidad 0,18; riesgo bajo 0,06; tamaño -0,01; reversión -0,11; devengos -0,24; poco apalancamiento -0,46.
- **Los 13 temas juntos (a igual volatilidad):** 1,32 (1990-2011), 1,49 (2012-16), -0,53 (2017-20), 1,10 (2021-25). Media simple desde 2012: 0,61 bruto.
- **Persistencia entre las 153 características (Spearman):** 2012-16 a 2017-20, -0,26; 2017-20 a 2021-25, -0,49; 1990-2011 a 2021-25, +0,53. Perseguir lo reciente habría fallado. En 2021-25 hay 14 de 153 con t>2.
- **French, grandes, enero-octubre de 2026:** valor +19,4 %, inversión +21,2 %, momentum +8,2 %, rentabilidad -20,7 %, volatilidad baja -28,9 %.
- **Fondos neutrales reales, Sharpe neto 2021 a oct-2026 / todo su historial:** Vanguard VMNFX 1,52 / 0,57; AQR QMNIX 1,27 / 0,56; BlackRock BDMIX 1,68 / 0,94. En 2017-20: -1,59, -1,78 y 0,42. Lista elegida por conocidos y supervivientes.
- **p32 en 2021-26:** 0,39 (TODOS) y 0,45 (DARWINEX). Correlación con VMNFX 0,46.
- **Fuentes nuevas:** Blitz y otros 2023 (FAJ; leída la nota de Robeco, no el artículo), Wang 2025 (leído el resumen y las secciones de costes y resultados), Lopez-Lira y Tang (leídas las secciones de costes y caída).
