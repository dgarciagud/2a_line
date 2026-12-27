# p48 · Estado del arte en inversión cross-sectional, contrastado con nuestras pruebas

23-12-2026. Revisión bibliográfica: no se ha ejecutado ningún backtest nuevo.
Pregunta: ¿qué funciona en empresas grandes, neto de costes y en años recientes, y qué nos falta por probar?

## Cifras leídas en el texto original

| Trabajo | Universo y periodo | Resultado | Para nosotros |
|---|---|---|---|
| Jensen, Kelly, Malamud, Pedersen, "ML and the Implementable Efficient Frontier" (documento de trabajo) https://www.aeaweb.org/conference/2024/program/paper/SYTF3aaz | EE. UU. por encima de la mediana NYSE (1.204 valores a fin de 2020), 1981-2020, 115 características | Sharpe neto: Portfolio-ML 1,38; Static-ML* 1,11; Multiperiod-ML* 1,16. Rotación mensual 0,32, apalancamiento 3,6, inversor de 10.000 M$. Mandan calidad, valor y momentum; la reversión a corto casi no aporta | No probado. El texto leído no da tabla por subperiodos ni solo S&P 500 |
| Azevedo, Hoegner, Velikov, "The Expected Returns on ML Strategies" https://www.aeaweb.org/conference/2025/program/paper/TihddefB | EE. UU., ponderado por capitalización, 2005-2021, solo anomalías ya publicadas | Mejor modelo (LSTM1): Sharpe bruto 0,94, neto 0,84. La mayoría de modelos no supera al mercado. Quintil de mayor tamaño: 0,66 %/mes bruto (t 3,13) | Es el mejor de nueve modelos. Usa analistas (IBES), que no tenemos |
| Guijarro-Ordonez, Pelger, Zanotti, "Deep Learning Statistical Arbitrage" https://arxiv.org/abs/2106.04028 | Unas 550 mayores, diario, 2002-2016 | Neto 0,94-1,24 con 1 a 15 factores IPCA salvo K=1 (0,85); coste 5 pb + 1 pb por corto | Acaba en 2016 |
| "Graph-Informed Deep Factor Model" https://arxiv.org/abs/2611.34209 | Histórico S&P 500, diario, 2015-2024 | Bruto 1,78; neto 1,34 / 0,90 / -0,43 con 1 / 2 / 5 pb | Nuestro coste es 7-9 pb: descartado |
| Chen, Kelly, Xiu, "Expected Returns and LLMs" https://arxiv.org/abs/2612.17923 | Noticias EE. UU. | Bruto 5,98 a igual peso, 1,72 por capitalización; en grandes la señal se disipa en 1-2 días | Noticias de pago |
| "The Information Content of News Embeddings" https://arxiv.org/abs/2611.33458 | RavenPack, 2004-2025 | Neto por capitalización negativo en todas las señales de la tabla | Descartado |
| Neuhierl y otros, "Timing the Factor Zoo" https://www.aeaweb.org/conference/2024/program/paper/8GNzb57Z | Más de 300 factores | En grandes, solo largos: Sharpe 0,525 con timing, 0,477 sin él, 0,314 el mercado; rotación 455 %/año | Mejora pequeña; coincide con p47 |
| Chen, Lopez-Lira, Zimmermann https://arxiv.org/abs/2212.10317 | 29.000 ratios contables y anomalías publicadas | Los predictores publicados pasan de 72 a 37 pb/mes tras su muestra | Minar más ratios no crea una fuente nueva |
| Barendse y Cheng, "Sharpe Ratio Inference after ML" https://arxiv.org/abs/2611.29747 | Método | El error al estimar la señal cambia los intervalos del Sharpe | Útil para la inferencia |

Resúmenes de los autores (Robeco), no el artículo completo:
- Blitz y otros, "The Term Structure of ML Alpha": con objetivo a un mes, el neto es casi cero desde 2004; con objetivos a 3, 6 y 12 meses y reglas de compra/mantenimiento mejora en 2004-2021. https://www.robeco.com/en-int/insights/2023/07/the-term-structure-of-machine-learning-alpha
- Blitz y otros, señales de corto plazo, MSCI World 1985-2021: alfa neta superior al 6 % con regla 10/50 y 25 pb. https://www.robeco.com/en-int/insights/2022/05/beyond-fama-french-alpha-from-short-term-signals

## No leídos
- Kelly, Kuznetsov, Malamud, Xu, "AI Asset Pricing Models" (NBER w33351): la web del NBER rechaza la descarga del PDF (403).
- Cramer, Drobetz, Otto: ya leído; ver la segunda adenda.
- Series temporales (Goyal-Jegadeesh 2018; Huang y otros 2020) y modelos por sector: solo resúmenes de búsqueda.

## Sección cruzada, series temporales o sectores
- **Series temporales:** su ventaja sobre la sección cruzada viene en gran parte de estar comprado neto. En nuestros datos: tendencia ETF 0,02 (réplica Muse1), momentum de sectores -0,14 y FRED-MD sin mejora (p47). La cesta pasiva SPY/IEF/GLD recoge esa prima sin predecir.
- **Sectores:** la evidencia externa favorece un modelo común con variables relativas al sector, no uno por sector. p27: 68 apuestas efectivas sin neutralizar, 247 neutralizando. p28 B (señales sectoriales): 0,61 en 2020-26, pero -0,58 al incluir las empresas que salieron del índice (2018-2021).
- **Conclusión:** motor cross-sectional neutral por sector, más cesta pasiva.

## Propuestas iniciales (el orden se revisa en la adenda)
1. **Aprender pesos con el coste dentro del objetivo** (tipo Portfolio-ML), entrenado en CPZ. Ataca un fallo medido: en p47 los modelos CPZ subieron el IC de 0,010 a 0,012-0,014 y el neto no mejoró.
2. **Objetivo a 6-12 meses** en vez de uno, como única variante de 1.
3. **Seguimiento en demo** de la combinación acciones + cesta, congelada.

Descartado: arbitraje estadístico diario, noticias, un modelo por sector, tendencia, timing macro y más ratios contables.

## Diseño y riesgos de la propuesta 1
- Entrenar en CPZ 1967-1989 y decidir en 1990-2011 con las 500 mayores. 2012-2026 solo se informa: ya está usada.
- CPZ también se ha usado en fases anteriores; 1990-2011 no es una muestra virgen.
- El 1,38 publicado no es trasladable: incluye años anteriores a 2000, unos 1.200 valores y apalancamiento 3,6; nosotros tenemos bruto máximo 1 y coste proporcional.
- Una sola configuración principal, con p32 y R2 como referencias.

## Adenda (23-12-2026): competición abierta de JKP
Fuente: https://jkpfactors.com/ctf/leaderboard y los 57 informes PDF que publica. EE. UU. sin micro ni nano caps, 402 características, test 1990-2023, **Sharpe bruto**. 100 modelos puntuados.

| Modelo | 1990-2023 | Periodo reciente |
|---|---|---|
| 1.º XGBoost sobre retorno residual, varios libros (WFX-SRB) | 5,52 | 2010s 4,55; 2020-23 2,34 |
| PARSE (11.º) | 4,74 | 2014-23 2,90; 2019-23 2,20 |
| Libros residuales neutrales por industria (13.º) | 4,47 | 2010-23 3,20 |
| Árboles + riesgo por clusters (29.º) | 3,68 | 2010-19 3,08; 2020-23 1,39 |
| Transformer de Kelly y otros, versión reducida (46.º) | 2,79 | no consta |
| Portfolio-ML con variables aleatorias (54.º) | 2,50 | no consta |
| Elastic net + riesgo (64.º) | ~2,0 | 2010-23 0,78; neto 0,45 / 0,12 a 5 / 10 pb |
| Peso igual | 0,49 | |

Lecturas:
- **Los primeros predicen el retorno residual** (sin factores comunes) y promedian varias carteras neutrales a esos factores. Portfolio-ML, mi propuesta 1, queda muy por debajo.
- **La construcción cuenta con señal amplia:** en el 29.º, con las mismas predicciones, de 1,38 (pesos por ranking) a 3,74 (optimizador). En nuestro p45 no ocurrió.
- **Tamaño:** mega caps solas 1,25 en un modelo de 2,79 (3-Signal Blend); grandes y mega 1,44 en uno de 2,51 (Decay-Aware CCAR).
- **Decaen todos.** 2020-23: entre 0,8 y 2,3 bruto.
- **Sesgos:** la tabla es pública y admite reenvíos, y las características se conocen a posteriori. Bruto, unas 2.000 acciones y apalancamiento de 2 a 7.

Estimación propia, grosera, para grandes empresas en 2020-23: bruto 1,0-2,3 por 0,45-0,57 = 0,45-1,3. Con rotación mensual de 1 vez el bruto y 8 pb se pierde ~1 %/año, es decir 0,25-0,45 de Sharpe con volatilidad del 2-4 %. **Neto: entre ~0 y ~1.** No garantiza 0,6.

### Orden revisado
1. **Datos JKP de la competición** (CRSP/Compustat, con empresas deslistadas; exigen cuenta WRDS). Cambian amplitud, características y supervivencia a la vez.
2. **p49 revisado:** objetivo de retorno residual, árboles + ridge promediados y varias carteras neutrales, con penalización de rotación. Con WRDS sobre JKP; sin WRDS, en CPZ (46 características, mensual), con menos potencia.
3. Demo de acciones + cesta.

Licencia: JKP es CC BY-NC y WRDS suele limitarse a uso académico. Antes de operar con señales derivadas hay que revisar las condiciones.

## Segunda adenda: Cramer, Drobetz y Otto (primera lectura: resumen y tablas 2 a 4; corregida abajo)
"Multi-Horizon Stock Return Prediction via Transformer-Based Deep Learning", 20-10-2026, https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7605161. PDF aportado por el usuario.
132 características JKP, todas las acciones de NYSE, NYSE American y NASDAQ sin nano caps, prueba 1988-2024. Tabla 2, **Sharpe bruto, 2003-2024**:

| Grupo | Red simple 1 / 3 / 6 / 12 meses | Transformer 1 / 3 / 6 / 12 meses |
|---|---|---|
| Todas | 2,99 / 2,10 / 1,21 / 0,59 | 3,10 / 1,81 / 1,18 / 1,16 |
| Grandes (percentil NYSE 50-80) | 0,89 / 0,60 / 0,35 / 0,30 | 0,94 / 0,65 / 0,50 / 0,66 |
| **Mega (percentil > 80)** | 0,77 / 0,51 / 0,27 / 0,20 | **0,78 / 0,70 / 0,60 / 0,67** |

- El neto por tamaño no se publica. El neto total 2003-2024 es 2,05 (transformer) y 1,94 (red simple) a un mes, casi todo de micro y small caps.
- Rotación anual de un lado, 2003-2024: 477 % a un mes y 77 % a doce.
- **Techo realista:** con 132 características y datos completos, en mega caps el Sharpe bruto ronda 0,6-0,8. Un neto de 0,6 solo con acciones está cerca de ese techo.
- **Horizonte:** alargarlo solo conserva la señal en mega caps con el transformer. En modelos que miran cada acción por separado (ridge, árboles, red simple) cae de 0,77 a 0,20. Por eso se retira de p49 la variante a 6-12 meses que propuse.

## Tercera adenda (23-12-2026 UTC): lectura del texto de Cramer y otros, y búsqueda ampliada

**Corrección.** La segunda adenda decía "leído completo" y no lo era. Ahora están leídos el método, los resultados, la importancia de variables y las figuras 3, 4, 5 y 7. Cambia una conclusión:
- El 0,78 de mega caps es la parte de empresas grandes de una cartera calculada para todo el mercado. El texto no describe modelos entrenados solo con grandes. **No es un techo**, como dije: es una referencia.

**Lo que hacen y nosotros no:**
1. Objetivo: el modelo aprende directamente los pesos que maximizan el Sharpe (MSRR), no la rentabilidad. Nosotros siempre hemos predicho rentabilidades.
2. Reentrenan cada mes con los 300 meses anteriores y promedian 5 semillas.
3. Transformer: 10 bloques, un millón de parámetros, unas 3.400 acciones al mes.

**Otros hallazgos:** operar solo el 5-20 % de las mayores diferencias de peso conserva buena parte del Sharpe con mucha menos rotación (figura 4, bruto). A un mes manda la reversión; en los últimos años ganan peso calidad y bajo apalancamiento. El Sharpe móvil del modelo a un mes cae a cerca de 2 tras 2020 y el de doce meses por debajo de 0,5 (figura 3). En la última década la red simple alcanza al transformer.
**Límites:** no mencionan el coste de los préstamos de cortos y usan las 132 características desde 1988, aunque muchas se publicaron después.

**Búsqueda ampliada**
- Wang, Gao, Harvey, Liu y Tao, "Machine Learning Meets Markowitz", NBER w34861 (febrero de 2026): entrenan pesos con riesgo, límites y costes dentro del objetivo. Solo leído el resumen y la cita de Cramer; sin cifras.
- Meng y Chen, arXiv 2605.23905 (resumen): 210 predictores hasta 2024; tras publicarse pierden un 47 % de media.
- V. Proux, GitHub quant-cross-section (no es un artículo): réplica independiente con S&P 500, datos gratuitos y 89 pruebas prerregistradas. Solo sobrevive la rentabilidad operativa (0,64 neto; Sharpe deflactado 0,43); ridge, LightGBM, redes, atención y texto de los 10-K no añaden nada.

**Primas por mercado (bruto, descriptivo)**

| Media de 13 temas JKP | 1990-2011 | 2012-2025 | 2019-2025 |
|---|---|---|---|
| EE. UU. | 1,04 | 0,58 | 0,34 |
| Mundo sin EE. UU. | 1,28 | 1,74 | 1,21 |
| Reino Unido | 0,86 | 1,18 | 0,57 |
| Alemania | 0,86 | 0,73 | 0,53 |
| Francia | 0,99 | 0,68 | 0,65 |
| Japón | 0,74 | 0,21 | 0,07 |

AQR (Century of Factor Premia, hasta 2026-02) coincide: selección de acciones con varios estilos, 2012-2026, 0,69 en EE. UU. y 1,96 en el resto. Tendencia en futuros (AQR TSMOM): 1,34 en 1985-2011 y 0,38 desde 2012.
Parte de la ventaja internacional es diversificación entre países: país a país es bastante menor. La rentabilidad es pequeña (1,6 % anual con largo 1 y corto 1), así que los costes pesan mucho.
