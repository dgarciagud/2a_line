# Línea 2.A · Variante "S&P 500": solo las 500 acciones de mayor capitalización

Es el mismo pipeline que `INFORME_2A.md`: mismas fases, reglas, hipótesis prerregistradas, cartera y costes. Lo único que cambia es el universo.

**Universo.** Cada mes se toman las **500 acciones de mayor LME**, el rango de capitalización conocido al formar la cartera. El panel CPZ no trae la capitalización en dólares, así que no puede replicarse la lista oficial del S&P 500. Esta aproximación se le parece en tamaño. Hay dos diferencias:
- el comité del S&P exige además liquidez, beneficios y representatividad sectorial;
- el universo CPZ solo incluye acciones con las 46 características completas.

Dentro del subuniverso se recalculan:
- el rango de las 46 características, en [−0,5; 0,5] por mes, como en CPZ;
- el objetivo en rango y el retorno desmediado;
- los pesos 1/N(t).

Datos:
- 299.599 observaciones acción‑mes;
- 500 acciones por mes, salvo en 1967, cuando el universo tenía 430;
- desde 1977, primer año fuera de muestra, son como mucho el 37 % del universo CPZ;
- desde 1985, menos del 25 %.

**Ejecución:** `UNIVERSE=sp500 python 0X_*.py` (ver README). Las salidas están en `variants/sp500/`. Los tests de integridad, incluidos el anti look‑ahead y la alineación con FF, pasan todos (`results/tables/f7_tests_integridad.csv`).

**Declaración.** Este universo se ha analizado **después** de ver el holdout del universo completo. En particular, ya se sabía que la prima del holdout se concentraba en las acciones pequeñas. Por eso el holdout de esta variante no es una prueba ciega. Se informa como análisis de robustez pedido expresamente, no como sustituto del análisis principal.

---

## 1. Resumen

| | Universo completo | **Top 500 ("S&P 500")** |
|---|---|---|
| Características que pasan el cribado | 31/46 | **21/46** |
| Clusters supervivientes (MDA) | 9 | **5**: momentum, SUV, reversión, rentabilidad (OP, PROF) y value (E2P, D2P) |
| Indicios de régimen | 0/5 | 1/4: reversión × volatilidad, t = 2,2. **No se confirma en el paso 2** |
| IC OOS 1977–2003, modelo principal | 0,098 (t 17,3) | **0,061 (t 8,5)** |
| Sharpe neto 1977–2003, modelo principal | 1,68 | **1,00** |
| ¿LightGBM mejora a lineal/ridge? Compuestos / 46 | No / Sí | **No / Sí** (t = 3,2 y 3,1) |
| **IC holdout 2004–2016, principal** | 0,066 (t 7,1) | **0,012 (t 1,2): no significativo** |
| **Sharpe neto holdout, principal** | 0,62 | **−0,08** (bruto 0,14) |
| α FF5+UMD holdout, principal | 0,94 %/mes (t 3,0) | **−0,30 %/mes (t −1,0)** |
| Mejor modelo en holdout (LightGBM‑46) | IC 0,078, Sharpe 0,92 | **IC 0,009, Sharpe −0,14** |

**Conclusión principal.** Entre las grandes empresas, la capacidad predictiva **existe en el descubrimiento** (IC 0,06, Sharpe neto ≈ 1, α con t ≈ 3,5). En cambio, **desaparece en 2004–2016**: el IC no es significativo, el Sharpe bruto es 0,14 y, tras 10 pb de costes, negativo. Ninguno de los 9 modelos tiene IC significativo en el holdout (t ≤ 1,5). Esto confirma lo que ya apuntaba la "mitad grande" del análisis principal: **la prima de 2004–2016 vivía en las acciones pequeñas**. En el segmento comparable al S&P 500 estas señales ya no baten al mercado.

---

## 2. Fases 1–2: qué sobrevive entre las grandes

**Cribado.** Pasan 21 características. Spread es significativa contra su hipótesis. Las más fuertes:

| Característica | IC | t |
|---|---|---|
| SUV | +0,022 | 6,5 |
| ST_REV | −0,041 | −6,2 |
| r12_7 | +0,043 | 5,8 |
| NI | −0,025 | −4,9 |
| r12_2 | +0,041 | 4,8 |
| CF | +0,021 | 4,5 |
| NOA | −0,017 | −4,3 |

Pierden la significación value (BEME, Q, CF2P, S2P), tamaño, rentabilidad sobre activos (ROA, RNA, PCM, PM), Rel2High y r2_1.

**Clusters.** Salen 11 (ARI = 0,83 frente a los temas JKP) y 5 superan el clustered MDA:

| Cluster | Miembros | IC compuesto | t MDA |
|---|---|---|---|
| short_term_reversal[ST_REV] | ST_REV | 0,041 | 5,2 |
| momentum[SUV] | SUV | 0,022 | 4,8 |
| momentum[r12_7] | r12_2, r12_7 | 0,045 | 3,5 |
| profitability[PROF] | OP, PROF | 0,017 | 2,1 |
| value[E2P] | D2P, E2P | 0,024 | 2,0 |

Bajo riesgo, inversión, emisión neta (NI) y accruals **no aportan** entre las grandes una vez están los demás, aunque varios pasen el cribado.

**Fama‑MacBeth con controles.** SUV sigue siendo la variable con mayor t: 9,2 en rango y 9,1 en %. Momentum (r12_7) da t = 3,2 en rango y 2,5 en %. Value[E2P] da t = 3,0 en rango y 1,1 en %. Rentabilidad[PROF] no es significativa (t ≈ 1,3–1,5).

## 3. Fase 3: régimen

| Cluster | R | γ | t | Percentil vs. sombras |
|---|---|---|---|---|
| momentum[r12_7] | Estado de mercado | +0,04 | 0,4 | 0,70 |
| momentum[r12_7] | Volatilidad de mercado | −0,21 | −1,2 | 0,88 |
| **reversión** | **Volatilidad de mercado** | **+0,35** | **2,2** | **0,99** → indicio |
| reversión | Dispersión | +0,07 | 0,7 | 0,70 |
| bajo riesgo | Diferencial de crédito | — | — | No contrastable: el cluster no sobrevive |

El indicio de Nagel (2012), mayor reversión con volatilidad alta, pasa el filtro. **No se confirma en el modelo** (M3 frente a M1, mismos folds): ΔIC = −0,0002 (t −0,2) y mejora solo en 10 de 27 años. Sin embargo, el Sharpe de M0 (M1 escalado por volatilidad) es 1,22 frente a 0,98 de M1. Escalar la exposición por la volatilidad *de la estrategia* ayuda más que modelar la interacción. El modelo final no incluye régimen.

## 4. Fase 4: modelos (OOS 1977–2003)

| Modelo | IC | t | Sharpe bruto | Sharpe neto | Turnover | α FF5+UMD %/mes (t) | R² |
|---|---|---|---|---|---|---|---|
| FM‑Lewellen (compuestos) | 0,062 | 9,3 | 1,27 | 1,04 | 3,06 | 1,01 (3,9) | 0,28 |
| **OLS agrupada (compuestos), PRINCIPAL** | 0,061 | 8,5 | 1,20 | 1,00 | 2,89 | 0,95 (3,6) | 0,39 |
| Ridge (compuestos) | 0,060 | 8,3 | 1,14 | 0,94 | 2,83 | 0,92 (3,5) | 0,40 |
| LightGBM (compuestos) | 0,062 | 9,4 | 1,26 | 1,05 | 2,84 | 0,98 (4,1) | 0,41 |
| Random forest (compuestos) | 0,063 | 9,1 | 1,24 | 1,03 | 2,86 | 0,99 (4,3) | 0,41 |
| OLS agrupada (46) | 0,057 | 7,9 | 1,18 | 0,99 | 2,35 | 1,20 (5,2) | 0,24 |
| Ridge (46) | 0,054 | 7,0 | 0,97 | 0,83 | 2,10 | 1,21 (4,3) | 0,32 |
| **LightGBM (46)** | **0,066** | **9,5** | **1,37** | **1,18** | 2,48 | **1,47 (6,1)** | 0,32 |
| EBM (46) | 0,063 | 9,0 | 1,29 | 1,12 | 2,37 | 1,43 (6,1) | 0,31 |

- **Escalera sobre compuestos.** Ningún escalón mejora. OLS → ridge empeora levemente (ΔIC −0,001, t −2,2). Ridge → LightGBM da +0,0016 (t 0,8). El principal vuelve a ser la **OLS agrupada sobre compuestos**.
- **46 características.** LightGBM supera a la OLS (ΔIC +0,009, t 3,2) y al ridge (+0,012, t 3,1). **La puerta del EBM se cumple** y se usa EBM. A diferencia del universo completo, el EBM, que es aditivo y sin interacciones, recoge casi toda la mejora: ΔIC +0,009 frente a ridge (t 3,2), y frente a LightGBM −0,003 (t −1,4, no significativo). **Entre las grandes la no linealidad es sobre todo de forma en variables individuales, no de interacciones.**
- **Valor de cada cluster.**
  - Con ridge solo son significativos momentum (+0,016, t 2,1) y reversión (+0,014, t 2,9).
  - Con LightGBM también SUV (t 2,6).
  - Rentabilidad y value no aportan valor incremental.
- **SHAP robusto** (6/6 subperiodos):
  - compuestos: momentum y SUV;
  - entre las 46: ST_REV, r12_7, r12_2, SUV y NOA.
- **Sobreajuste.**
  - El Sharpe máximo esperado bajo H0 es 0,88 anual, con N efectivo de 57.
  - DSR: LightGBM‑46 0,91, EBM‑46 0,83 y principal 0,66. **Ninguno llega a 0,95.**
  - PBO: 0,02 con todos los intentos y **0,28 solo entre modelos**. Elegir el mejor modelo entre grandes empresas tiene un riesgo de sobreajuste apreciable.

## 5. Fase 5: holdout 2004–2016

| Modelo | IC (t) | % meses IC>0 | Sharpe bruto | Sharpe neto | α FF5+UMD %/mes (t) | Drawdown máximo |
|---|---|---|---|---|---|---|
| **OLS agrupada (compuestos), PRINCIPAL** | 0,012 (1,2) | 52 % | 0,14 | −0,08 | −0,30 (−1,0) | −47 % |
| FM‑Lewellen | 0,012 (1,2) | 53 % | 0,09 | −0,18 | −0,32 (−1,0) | −51 % |
| LightGBM (compuestos) | 0,012 (1,4) | 57 % | 0,23 | −0,06 | −0,23 (−0,9) | −48 % |
| Random forest (compuestos) | 0,015 (1,5) | 53 % | 0,28 | 0,02 | −0,16 (−0,5) | −43 % |
| LightGBM (46) | 0,009 (0,9) | 54 % | 0,03 | −0,14 | −0,16 (−0,5) | −59 % |
| EBM (46) | 0,008 (0,8) | 53 % | 0,00 | −0,15 | −0,20 (−0,7) | −54 % |

- **Encogimiento del IC: 76–92 %**, muy por encima del 30–50 % que anticipa la guía. Los signos no se invierten, pero las señales **no son significativas**.
- **DSR**: 0 con el umbral exigente. Con multiplicidad solo del holdout, como mucho 0,40.
- **IC anual del modelo principal.** Positivo en 2004‑05 y 2011‑12, ≈ 0 o negativo en 2006‑10, positivo en 2015 y negativo en 2016. Los años 2008, 2009 y 2016 restan cada uno entre −15 % y −18 % de LS neto.
- **La pérdida viene de antes.** En el OOS del descubrimiento, el IC por quinquenios cae de 0,08–0,09 (1975‑89) a 0,03–0,07 (1990‑2003). El holdout continúa esa tendencia (McLean y Pontiff, 2016; Chordia, Subrahmanyam y Tong, 2014).

**Características conocidas en el holdout (top 500)**:

| Señal | IC (t) |
|---|---|
| OP | 0,017 (2,2) |
| r12_2 | 0,016 (1,1) |
| LME | 0,012 (1,5) |
| MktBeta (−) | 0,010 (0,6) |
| ST_REV | 0,009 (0,8) |
| **SUV** | **0,001 (0,2)** |
| BEME | −0,003 (−0,3) |
| Investment | −0,007 (−0,9) |

Solo la rentabilidad operativa mantiene un IC significativo.

## 6. Comparación con el mercado y los factores

| Serie (Sharpe anual) | 1977–2003 | 2004–2016 |
|---|---|---|
| **Principal, LS neto (top 500)** | **1,00** | **−0,08** |
| LightGBM‑46, LS neto (top 500) | 1,18 | −0,14 |
| Pata larga del principal − RF (EW, top 500) | 0,58 | 0,48 |
| Mercado + overlay LS | 1,04 | 0,34 |
| **Mercado Mkt‑RF (proxy S&P 500)** | 0,46 | **0,54** |
| UMD | 0,74 | 0,03 |
| AQR QMJ / BAB | 0,76 / 0,99 | 0,48 / 0,77 |
| % de señales Chen‑Zimmermann por debajo del principal | 79 % | 10 % |

**Ledoit‑Wolf (ΔSharpe, p):**

| | Principal frente al mercado | LightGBM‑46 frente al mercado | Principal frente a BAB |
|---|---|---|---|
| 1977–2003 | +0,54 (p 0,07) | **+0,73 (p 0,016)** | ≈ 0 |
| 2004–2016 | −0,62 (p 0,15) | −0,68 (p 0,13) | **−0,85 (p 0,03)**: BAB es mejor |

**¿Bate al S&P 500?** Entre las grandes, solo LightGBM‑46 lo batió con significación, y solo en 1977–2003. En 2004–2016 ninguna variante lo bate. La cartera larga (decil superior equiponderado) obtiene Sharpe 0,48, frente a 0,54 del mercado, y añadir el overlay long-short **empeora** al mercado (0,34).

## 7. Spanning por cluster y catálogo

| Cluster | α desc. %/mes (t) | α holdout %/mes (t) |
|---|---|---|
| reversión | 0,73 (3,0) | −0,50 (−1,5) |
| SUV | 0,30 (2,2) | **−0,40 (−2,4)** |
| momentum[r12_7] | 0,40 (2,0) | −0,02 (−0,1) |
| profitability[PROF] | −0,07 (−0,5) | 0,38 (1,5) |
| value[E2P] | −0,11 (−0,8) | −0,03 (−0,2) |

**Ningún cluster es "factor nuevo"** (t ≥ 3 en ambos periodos) entre las grandes. **SUV, el candidato del universo completo, no se sostiene en las grandes empresas.** En 2004–2016 su α es incluso negativo y significativo. Su alfa en el holdout del universo completo venía de las pequeñas.

**Catálogo (top 500)** en `results/tables/f8_catalogo_46.csv`:

| Decisión | Características |
|---|---|
| **ROBUSTA** | **SUV, ST_REV, r12_7 y r12_2.** Solo en el descubrimiento: el holdout conserva el signo SHAP, pero sus IC no son significativos. |
| Superviviente vía cluster | E2P, D2P, PROF y OP |
| Redundante | NI, CF, NOA, Resid_Var, DPI2A, Variance, IdioVol, Beta, Investment, MktBeta, OA, AC y OL |
| Descartada | Las otras 25 |

## 8. Lectura para el TFM

1. **Robustez por tamaño.** Las señales clásicas (reversión, momentum, SUV, rentabilidad y value) funcionaron en las grandes empresas hasta los 90. Con más fuerza en los 70‑80, y con la mitad de IC que en el universo completo.
2. **En el holdout desaparecen entre las grandes.** Esto es coherente con la literatura de arbitraje y publicación: las grandes empresas son las más baratas de arbitrar. Los resultados del análisis principal en 2004–2016 dependen de las acciones pequeñas, donde los costes reales superan los 10 pb supuestos.
3. **No linealidad.** Entre las grandes es de forma (EBM ≈ LightGBM), no de interacciones. En el universo completo las interacciones explicaban la mayor parte de la mejora.
4. **Para un inversor limitado al S&P 500**, ninguno de estos modelos habría añadido valor frente al índice en 2004–2016.

## 9. Consideraciones sectoriales

Detalle en la sección 8 ter de `INFORME_2A.md`; las tablas están en `results/tables/f9_*`.
- Entre las grandes, las carteras de los modelos están muy inclinadas por sectores: el 46 % del peso de cada pata está en sectores distintos, y la apuesta sectorial explica el 32 % de la varianza del long-short. Pero **no genera rentabilidad**: toda la prima del descubrimiento viene de la selección dentro del sector (1,51 %/mes, t = 8,1).
- **Neutralizar por sector mejora mucho el descubrimiento:**
  - modelo principal: Sharpe neto de 0,95 a 1,55 y α de 0,82 (t 3,2) a 1,08 %/mes (t 6,6);
  - LightGBM‑46: Sharpe de 1,15 a 1,77.

  En el holdout no hay señal y la versión neutral es algo peor (Sharpe −0,33 frente a −0,11).
- El momentum de la industria pesa más entre las grandes: IC de 0,031 frente a 0,041 el de la acción. En el universo completo, 0,022 frente a 0,053.

### Estrategia aplicada dentro de cada sector (`10_sector_strategies.py`)

Quintiles dentro del sector, 10 pb. Durbl, Telcm y Utils no llegan a 20 acciones al mes y Chems solo en 29 meses.

| Sector | Descubrimiento: IC principal (t) | Sharpe neto | Holdout: IC principal (t) | Sharpe neto |
|---|---|---|---|---|
| Manuf | 0,074 (8,6) | 1,11 | 0,024 (1,6) | 0,08 |
| Other | 0,066 (6,7) | 0,89 | 0,022 (1,4) | −0,15 |
| Hlth | 0,068 (5,3) | 0,82 | −0,009 (−0,6) | −0,57 |
| Money | 0,084 (2,8) | 0,82 | −0,002 (−0,1) | −0,01 |
| Shops | 0,058 (6,8) | 0,73 | 0,011 (0,8) | −0,16 |
| NoDur | 0,049 (5,3) | 0,66 | 0,003 (0,2) | −0,30 |
| Enrgy | 0,056 (5,0) | 0,55 | −0,005 (−0,3) | −0,49 |
| BusEq | 0,039 (4,0) | 0,40 | −0,007 (−0,5) | −0,24 |

La pérdida de señal después de 2003 afecta a todos los sectores por igual: no es un problema de composición sectorial. LightGBM‑46 da el mismo patrón (tabla `f10_estrategia_por_sector.csv`). El piloto 2018–2021 con datos de EDGAR repite el análisis en `pilot/INFORME_PILOTO.md`, sección 5 ter.
