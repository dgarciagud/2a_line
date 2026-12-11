# Piloto S&P 500 2017–2021: las 46 características con datos gratuitos y test ciego

**Pregunta.** ¿Se pueden reconstruir las 46 características del estudio, fuera de la base CPZ y con datos gratuitos, para los miembros reales del S&P 500? Y, si se aplican los modelos congelados de la variante sp500, ¿mantienen capacidad predictiva después de 2016?

**Respuesta corta.**
1. **Sí se pueden construir.**
   - 39 de las 46 características tienen cobertura ≥ 76 %.
   - Sus carteras se mueven con los factores publicados que deberían replicar: valor 0,84–0,90, momento 0,87, inversión 0,59, tamaño 0,73, reversión −0,85 (signo esperado).
   - Rentabilidad: la correlación es baja, 0,16, pero también lo es en los datos CPZ de las grandes empresas (0,18–0,28).
2. **El test ciego 2018–2021 confirma el holdout 2004–2016 de la variante sp500.**
   - Ningún modelo tiene IC significativo: IC 0,011–0,019, t ≤ 1,4.
   - Ninguno tiene Sharpe neto relevante ni α frente a FF5+UMD.
   - La magnitud del descubrimiento (IC 0,061) queda rechazada con t ≈ 3,4.
   - Entre las grandes empresas, estas señales no baten al mercado después de 2003.

---

## 1. Datos

| Fuente | Uso | Cobertura |
|---|---|---|
| AlgoSeek, barras diarias S&P 500 (repo ML4T de Jansen) | Precios ajustados por splits y dividendos, volumen, máximos y mínimos, factores de ajuste. Pertenencia histórica al índice (las barras solo incluyen a los miembros: sin sesgo de supervivencia). | 2017‑01 a 2021‑12, ~505 valores/mes, 629 `sec_id` |
| SEC EDGAR, API `companyfacts` (XBRL) | Estados financieros anuales, acciones en circulación | 640 CIK |
| SEC EDGAR, API `submissions` | Fecha real de presentación de cada 10‑K | 18.004 10‑K |
| SEC `company_tickers.json` y `cik-lookup-data.txt` | Ticker → CIK (vigente) y nombre → CIK (histórico) | — |
| Ken French (ya en el proyecto) | Factores diarios para Beta, IdioVol, Resid_Var y MktBeta; factores mensuales para el spanning | — |
| CPZ, variante sp500 (ya en el proyecto) | Entrenamiento de los modelos (2007–2016) | — |

**Cartera de cada mes:** se usan los miembros reales del S&P 500 al cierre de t−1, no los 500 mayores por capitalización como en la variante sp500 de CPZ.

## 2. Construcción

### 2.1 Calendario (sin look-ahead)

La fila (t, valor) lleva el retorno del mes t y solo información conocida al cierre de t−1, igual que en CPZ.

- **Mercado (14 características).**
  - Las ventanas de retorno (ST_REV = t−1, r2_1 = t−2, r12_2, r12_7, r36_13, LT_Rev) se calculan exactamente como se identificaron en CPZ.
  - Las características diarias se calculan con los días del mes t−1 o con ventanas que terminan en t−1:
    - Variance, Resid_Var (FF3) y Spread (Corwin–Schultz);
    - Beta e IdioVol (252 días);
    - MktBeta (Frazzini–Pedersen);
    - Rel2High;
    - SUV (Garfinkel).
- **Capitalización (LME).** Precio bruto de cierre de t−1 × acciones en circulación. Las acciones son el último dato presentado antes del cierre de t−1 (portada `dei`, si no balance, si no media ponderada básica). Se llevan a la base de splits de t−1 con el factor acumulado de AlgoSeek.
- **Contables (30 características).** Se mantiene el convenio Fama–French de CPZ: las características se actualizan en julio. Para t entre julio de y y junio de y+1 se usa el 10‑K del ejercicio cerrado en y−1, **y solo si su fecha de presentación real es anterior a t**. Los ratios de precio usan la capitalización de diciembre de y−1.

### 2.2 Point-in-time: un hallazgo sobre la API de la SEC

`companyfacts` **no** guarda cada presentación de cada dato. Guarda cada valor distinto una sola vez, con la **última** presentación que lo repitió. Por ejemplo, el beneficio de Ford de 2021 aparece como "presentado en 2024", porque el 10‑K de 2024 lo repite como comparativo.

Si se usa la fecha `filed` de la API:
- se retrasa artificialmente la disponibilidad;
- y, si se agrupa por presentación, se pierden datos.

Solución adoptada:
- **Valor:** la entrada más antigua de cada periodo, es decir, el valor tal como se publicó. Si un dato se reexpresó, el valor original sobrevive como entrada aparte, con fecha anterior.
- **Disponibilidad:** la fecha del 10‑K original del ejercicio, tomada de la API `submissions`, que lista cada presentación con su fecha.
- Se descartan las entradas presentadas más de 3 años después (las cuentas solo repiten 2–3 ejercicios).
- **NI (emisión neta):** las acciones medias de cada 10‑K están en la base de splits de su fecha de presentación. Se corrigen con el factor de AlgoSeek entre ambas fechas.

Resultado: los datos contables son point-in-time, sin reexpresiones posteriores ni relleno hacia atrás. Es más estricto que CPZ/Compustat, que usa valores reexpresados.

### 2.3 Enlace valor → empresa (sec_id → CIK)

| Paso | Valores |
|---|---|
| Ticker vigente en `company_tickers.json` | 497 `sec_id` |
| Recuperados por nombre (`cik-lookup-data.txt`) y validados con el nombre de la entidad y los años con 10‑K | 122 (fusionadas o excluidas: Aetna, Celgene, Red Hat, Twitter, Xilinx…) |
| Tickers reutilizados por otra empresa (BBT→Beacon, IR, DOW, XOM→holding 2026, BLK…) | Detectados y corregidos (`p2b_names.py`, `p4_mapeos_descartados.csv`) |
| Reorganizaciones en holding con cambio de CIK (Disney, Cigna, Broadcom, Fox, Xerox, Apache) | 7 enlaces manuales verificados, con 2 CIK cuando el cambio cae dentro de la muestra |
| **Total** | **626 de 629** `sec_id` (sin CIK: FRC y SBNY, bancos supervisados por la FDIC; STJ, un solo mes) |

**Sin capitalización (2 % de las filas).**
- Empresas con varias clases de acciones cuyo total no publica la API (BRK.B, V, STZ, TSN, DISCA/K, BKR, SPG).
- Bancos que presentan ante la FDIC y no ante la SEC (FRC, SBNY).

### 2.4 Definiciones

Las definiciones aproximan las de Freyberger, Neuhierl y Weber (2020) con etiquetas XBRL (`p3_fundamentals.py`, `p4_characteristics.py`).

- BE = patrimonio + impuestos diferidos − preferentes.
- OP = (ventas − coste de ventas − SGA − intereses)/BE. Si falta el desglose de costes, se usa (beneficio operativo − intereses)/BE.
- PROF y PCM usan el beneficio bruto (ventas − coste de ventas, o la etiqueta `GrossProfit`).
- AC y OA son la variación del capital circulante operativo (sin caja ni deuda a corto, menos amortización en OA).
- NOA = activos operativos − pasivos operativos.

Diferencias con CPZ: no hay Compustat (las etiquetas XBRL varían entre empresas), la vista es point-in-time en lugar de reexpresada, y el universo son los miembros reales del índice.

**Rango.** Cada mes: (rango − 1)/(n − 1) − 0,5 entre los miembros. Los faltantes se imputan a 0 (rango mediano), como en CPZ.

## 3. Cobertura (2018–2021, antes de imputar)

| Cobertura | Características |
|---|---|
| ≥ 95 % | Variance, ST_REV, Spread, Resid_Var, SUV, r2_1, Lev, AT, NOA, Investment, ROA, C, LME, LTurnover, Beta, IdioVol, E2P, A2ME, Q, CF2P, Rel2High, D2A, CTO, MktBeta, ROE, ATO, NI |
| 80–95 % | r12_2, r12_7, S2P, BEME, DPI2A, D2P, OA, OP |
| 60–80 % | AC, CF, RNA, PM, PCM, PROF, OL |
| < 60 % | SGA2S y FC2Y (55 %): bancos, aseguradoras y eléctricas no publican SGA; r36_13 (42 %): solo desde 2020 |
| 0 % | **LT_Rev**: necesita 60 meses de historia y AlgoSeek empieza en 2017 |

Detalle por año: `results/p4_cobertura_46.csv`.

## 4. Validación de la construcción

No hay solape temporal con CPZ (que termina en 2016). Por eso se comprueba que el long-short por deciles de cada característica construida se mueve con el factor publicado que debería replicar. Como referencia se da la misma correlación en el panel CPZ de las 500 mayores (2007–2016):

| Característica | Factor | Piloto 2017–21 | CPZ grandes 2007–16 |
|---|---|---|---|
| BEME | HML | **0,84** | 0,45 |
| A2ME | HML | **0,90** | — |
| r12_2 | UMD | **0,87** | 0,91 |
| −Investment | CMA | **0,59** | 0,61 |
| −LME | SMB | **0,73** | — |
| ST_REV | ST_Rev | **−0,85** (signo esperado) | — |
| Beta | Mkt‑RF | **0,69** | — |
| OP | RMW | 0,16 | 0,28 |
| PROF | RMW | 0,16 | 0,18 |

Valor, momento, inversión, tamaño, reversión y beta se replican bien. La rentabilidad apenas co-varía con RMW, pero **tampoco lo hace en CPZ entre las grandes**: RMW es un factor de todo el mercado, con mucho peso en las pequeñas.

## 5. Test ciego 2018–2021

**Protocolo** (`p5_blind_test.py`, todo congelado antes de mirar los resultados):
- Entrenamiento: panel CPZ de la variante sp500, última ventana de 10 años (meses de retorno 2007–2016, purga de 1 mes).
- Especificaciones, clusters, signos e hiperparámetros: los congelados en el descubrimiento sp500.
- Puerta EBM: la de la variante (sí para 46 características, no para compuestos).
- Modelos entrenados una sola vez y aplicados sin reajuste a las características del piloto. **No hay reentrenamiento anual**, a diferencia del holdout 2004–2016 (walk-forward con ventana de 10 años hasta el año anterior): CPZ termina en 2016, así que el modelo que predice 2021 usa datos hasta 2016. Esto pone al piloto en ligera desventaja frente al holdout. No parece decisivo (el IC de 2018 no es mejor que el de 2021, y el holdout, que sí reentrenaba, da lo mismo), pero no está contrastado. Se contrasta en la sección 5 bis con un walk-forward anual que añade los datos del propio piloto: la conclusión no cambia.
- Cartera: deciles equiponderados, long-short, 10 pb por unidad de turnover.
- 2017 se informa aparte porque r12_2, r12_7 y Rel2High aún no tienen sus 12 meses de historia.

**Resultados 2018–2021 (48 meses):**

| Modelo | IC (t NW) | % meses IC>0 | Sharpe bruto | Sharpe neto | α FF5+UMD %/mes (t) | Drawdown máx. |
|---|---|---|---|---|---|---|
| **OLS agrupada (compuestos), principal sp500** | 0,011 (0,7) | 54 % | 0,00 | −0,14 | −0,50 (−1,8) | −32 % |
| FM‑Lewellen (compuestos) | 0,013 (0,8) | 60 % | 0,36 | 0,13 | −0,28 (−0,7) | −29 % |
| LightGBM (compuestos) | 0,014 (1,2) | 58 % | 0,28 | −0,04 | −0,08 (−0,2) | −24 % |
| OLS agrupada (46) | 0,019 (1,4) | 60 % | 0,75 | 0,48 | 0,34 (0,9) | −13 % |
| Ridge (46) | 0,016 (1,1) | 58 % | 0,12 | −0,02 | −0,04 (−0,1) | −24 % |
| LightGBM (46), mejor en el descubrimiento sp500 | 0,019 (1,4) | 58 % | −0,02 | −0,17 | −0,15 (−0,4) | −30 % |
| EBM (46) | 0,017 (1,2) | 65 % | −0,06 | −0,16 | −0,21 (−0,5) | −34 % |
| *Señal simple: −ST_REV* | 0,034 (1,5) | 56 % | 0,42 | 0,24 | 0,06 (0,1) | −30 % |
| *Señal simple: OP* | 0,022 (1,7) | 50 % | 0,97 | 0,96 | 0,17 (0,6) | −10 % |
| *Señal simple: r12_2* | −0,021 (−0,8) | 42 % | −0,29 | −0,35 | −0,39 (−1,6) | −50 % |
| *Señal simple: BEME* | −0,042 (−1,5) | 42 % | −0,53 | −0,54 | −0,24 (−0,9) | −54 % |

**Lectura.**
- **Ningún modelo es significativo.** Los IC son pequeños y positivos (0,011–0,019, t ≤ 1,4), con el mismo orden que el holdout sp500 2004–2016 (0,009–0,012). El Sharpe neto y el α son ≈ 0 en todos.
- **Potencia.** Con 48 meses y una dispersión mensual del IC ≈ 0,10, el error estándar del IC medio es ≈ 0,015.
  - El test **detectaría** un IC del tamaño del descubrimiento sp500 (0,061, t ≈ 4).
  - La diferencia entre lo observado y el descubrimiento tiene t ≈ 3,4: **se rechaza que la capacidad predictiva del descubrimiento siga vigente**.
  - No se puede distinguir un IC pequeño (≈ 0,01–0,02) de cero.
- **La complejidad no ayuda.** LightGBM y EBM no superan a la OLS sobre las 46 características. Como en el holdout, la ventaja no lineal del descubrimiento no se traslada.
- **Señales individuales en un periodo atípico.** 2018–2021 fue malo para valor (BEME −0,54 de Sharpe) y para momento (choques de 2020). Rentabilidad (OP, Sharpe 0,96) y reversión fueron positivas, pero no significativas.
- **2017 (ventanas incompletas)** sale mejor (IC 0,03–0,07). Son solo 11 meses y con características incompletas: no cambia la conclusión.

**Prueba solo con características de mercado** (`p5_test_ciego_solo_mercado.csv`, las contables imputadas a 0): da prácticamente lo mismo. Añadir las fundamentales de EDGAR no rescata la señal.

### 5 bis. Robustez: reentrenamiento anual con los datos del piloto

`p7_walkforward.py` repite el protocolo del holdout 2004–2016:
- para predecir el año Y se reentrena con los meses de retorno de [Y−10, Y−1], con purga de 1 mes y los hiperparámetros congelados;
- las filas hasta 2016 son de CPZ sp500 y las de 2017 en adelante, del piloto;
- para 2021, 4 de los 10 años de entrenamiento son del piloto.

| Modelo | IC entrenamiento único (t) | IC reentreno anual (t) | Sharpe neto único → anual | α anual %/mes (t) |
|---|---|---|---|---|
| OLS agrupada (compuestos), principal | 0,011 (0,7) | 0,028 (1,2) | −0,14 → 0,26 | −0,16 (−0,4) |
| FM‑Lewellen (compuestos) | 0,013 (0,8) | 0,030 (1,2) | 0,13 → 0,18 | −0,20 (−0,4) |
| LightGBM (compuestos) | 0,014 (1,2) | 0,020 (1,0) | −0,04 → −0,06 | −0,31 (−0,8) |
| OLS agrupada (46) | 0,019 (1,4) | 0,022 (1,2) | 0,48 → 0,16 | −0,26 (−0,4) |
| Ridge (46) | 0,016 (1,1) | 0,024 (1,2) | −0,02 → 0,20 | −0,08 (−0,1) |
| LightGBM (46) | 0,019 (1,4) | 0,026 (1,3) | −0,17 → 0,09 | −0,10 (−0,2) |
| EBM (46) | 0,017 (1,2) | 0,025 (1,2) | −0,16 → 0,16 | 0,13 (0,3) |

IC por año del principal, único → anual:

| Año | Único | Anual |
|---|---|---|
| 2018 | 0,023 | 0,029 |
| 2019 | 0,011 | 0,071 |
| 2020 | 0,013 | 0,023 |
| 2021 | −0,004 | −0,013 |

**Lectura.**
- Reentrenar cada año sube el IC medio en todos los modelos (+0,003 a +0,017). La mejora se concentra en **2019**: IC ≈ 0,07 en todos los modelos, el primer año con dos años del piloto en el entrenamiento.
- En 2021 el IC vuelve a ser ≈ 0 o negativo.
- **Nada es significativo** (t ≤ 1,3). El Sharpe neto está entre −0,06 y 0,26 y ningún α es distinto de 0.
- La conclusión no cambia: la falta de reentrenamiento penalizaba algo al test ciego, pero no explica la ausencia de señal.
- **Cautela con 2019.** Parte de la mejora puede venir de que el modelo aprende particularidades de la construcción del piloto (imputaciones, definiciones XBRL) y no de una prima económica.

Tablas: `results/p7_walkforward_vs_unico.csv`, `p7_ic_por_anio.csv`, `p7_tamano_entrenamiento.csv`.

### 5 ter. Resultados por sector (2018–2021)

`p8_sectors.py`. Sector: código SIC de la empresa en EDGAR (API `submissions`), agrupado en los 12 sectores de Fama‑French. Es el SIC actual, no el de cada fecha, pero las grandes empresas rara vez cambian de sector. Composición media del S&P 500: Money 20 %, BusEq 16 %, Other 14 %, Shops 9 %, Manuf 8 %, Hlth 8 %, NoDur 7 %, Utils 6 %, Enrgy 4 %, Chems 4 %, Telcm 2 %, Durbl 2 %.

En cada sector la estrategia se aplica por separado: IC de Spearman dentro del sector y long-short por quintiles dentro del sector (10 pb). Durbl y Telcm no llegan a 15 acciones al mes. Se evalúan las predicciones con entrenamiento único (test ciego) y con reentrenamiento anual (5 bis).

| Sector | Acciones/mes | Principal: IC (t), único / anual | LightGBM‑46: IC (t), único / anual | OLS‑46: IC (t), único / anual | OLS‑46: Sharpe neto, único / anual |
|---|---|---|---|---|---|
| **BusEq** | 79 | 0,004 (0,2) / 0,017 (0,7) | 0,015 (0,7) / 0,031 (1,7) | **0,046 (2,9) / 0,048 (2,8)** | **1,56 / 1,59** |
| Hlth | 42 | 0,003 (0,1) / 0,017 (0,7) | **0,052 (3,1) / 0,046 (2,0)** | 0,019 (1,0) / 0,026 (1,0) | 0,57 / 0,35 |
| Other | 68 | 0,030 (1,2) / 0,043 (1,6) | 0,030 (1,3) / 0,044 (2,1) | 0,012 (0,6) / 0,031 (1,3) | −0,39 / 0,06 |
| NoDur | 33 | 0,002 (0,1) / 0,023 (0,6) | −0,034 (−1,2) / 0,008 (0,2) | 0,047 (1,7) / 0,051 (1,6) | 0,52 / 0,32 |
| Manuf | 42 | 0,003 (0,1) / −0,003 (−0,1) | 0,028 (0,9) / 0,027 (0,8) | 0,025 (0,9) / 0,013 (0,4) | 0,13 / 0,36 |
| Shops | 45 | 0,011 (0,4) / 0,034 (1,3) | 0,007 (0,3) / 0,011 (0,4) | −0,021 (−0,8) / −0,023 (−0,7) | −0,59 / −1,01 |
| Money | 100 | −0,004 (−0,1) / 0,027 (0,8) | 0,018 (0,7) / −0,003 (−0,1) | −0,014 (−0,3) / −0,018 (−0,5) | −0,27 / −0,45 |
| Utils | 30 | −0,026 (−1,2) / −0,009 (−0,4) | −0,012 (−0,4) / −0,015 (−0,5) | −0,021 (−0,6) / −0,022 (−0,8) | −0,92 / −0,38 |
| Enrgy | 21 | −0,009 (−0,3) / −0,001 (0,0) | −0,052 (−1,5) / −0,026 (−1,0) | 0,016 (0,4) / 0,000 (0,0) | 0,35 / −0,18 |
| Chems | 20 | 0,012 (0,3) / −0,005 (−0,1) | 0,002 (0,0) / −0,007 (−0,2) | −0,017 (−0,7) / −0,044 (−1,3) | −0,48 / −0,07 |

**Lectura.**
- **El modelo principal no es significativo en ningún sector**, con ninguna de las dos versiones (el mayor t es 1,6).
- **Tecnología (BusEq) con OLS‑46** es el único caso que se repite con las dos versiones: IC ≈ 0,047 (t ≈ 2,8–2,9), Sharpe neto ≈ 1,6 y α frente a FF5+UMD de 0,9–1,0 %/mes (t 2,9–3,3).
- **Salud con LightGBM‑46** destaca con entrenamiento único (t 3,1), pero baja a t 2,0 con reentrenamiento anual.
- Utilities, energía, química y financieras tienen IC ≈ 0 o negativo.
- **Búsqueda múltiple.** Son 10 sectores × 3 modelos × 2 versiones, es decir, 60 contrastes: solo por azar cabe esperar unos 3 con |t| > 2, que es lo que aparece. Con Bonferroni para 30 contrastes el umbral es t ≈ 3,1 y el caso BusEq queda en el límite. En el universo completo, tecnología fue también el sector más robusto del holdout 2004–2016, pero en el top 500 de ese holdout su IC era −0,007. Es una hipótesis para contrastar con datos de 2022 en adelante, no un resultado.

**Cartera global.**

| Modelo (predicciones) | Asignación sectorial %/mes (t) | Selección dentro del sector %/mes (t) | Sharpe neto: sin neutralizar → neutral por sector |
|---|---|---|---|
| Principal, entrenamiento único | 0,21 (1,0) | −0,20 (−0,4) | −0,14 → −0,16 |
| Principal, reentreno anual | 0,33 (1,8) | 0,20 (0,4) | 0,26 → 0,10 |
| LightGBM‑46, reentreno anual | 0,09 (0,3) | 0,21 (0,6) | 0,10 → −0,28 |
| OLS‑46, entrenamiento único | 0,24 (1,2) | 0,28 (1,1) | 0,48 → 0,11 |

- Ni la asignación sectorial ni la selección dentro del sector son significativas.
- En el descubrimiento la selección dentro del sector lo explicaba todo. Aquí ha desaparecido, y el poco rendimiento que queda viene en parte de inclinaciones sectoriales.
- Por eso **neutralizar por sector empeora el Sharpe** en todos los casos del piloto, al revés que en el descubrimiento (por ejemplo, de 0,95 a 1,55 en el top 500).

Tablas: `results/p8_estrategia_por_sector.csv` y `results/p8_cartera_global_sectores.csv`.

### 5 quater. Modelos entrenados por sector (2018–2021)

`p9_sector_training.py`. Para cada sector se entrena solo con sus acciones, con los hiperparámetros congelados: hasta 2016 con CPZ sp500 y el sector inferido, desde 2017 con el piloto y el sector SIC (los mismos 12 sectores, pero dos clasificaciones distintas). Se hacen las dos versiones, entrenamiento único y reentrenamiento anual, y se comparan con el modelo común sobre las mismas filas.

| Entrenamiento | Modelo | IC común → por sector | ΔIC (t) | Sharpe neto (neutral por sector) común → por sector |
|---|---|---|---|---|
| Único | Principal (OLS compuestos) | 0,006 → 0,010 | +0,005 (0,4) | −0,15 → −0,24 |
| Único | Ridge‑46 | 0,014 → 0,000 | −0,013 (−1,5) | −0,06 → −0,27 |
| Único | LightGBM‑46 | 0,014 → 0,016 | +0,002 (0,2) | −0,27 → −0,11 |
| Anual | Principal | 0,018 → 0,023 | +0,005 (0,4) | 0,10 → 0,05 |
| Anual | Ridge‑46 | 0,013 → 0,015 | +0,002 (0,2) | −0,16 → −0,03 |
| Anual | LightGBM‑46 | 0,014 → 0,014 | 0,000 (0,0) | −0,25 → −0,01 |

- **Entrenar por sector no cambia nada en el piloto:** ninguna diferencia es significativa (|t| ≤ 1,5) y el Sharpe neto sigue en torno a 0.
- Por sector no hay ningún patrón estable. Los ΔIC con |t| > 1,5 cambian de signo según el modelo y la versión: Money y Utilities salen a favor del modelo por sector, Durbl en contra.
- LightGBM por sector da predicciones constantes en los sectores pequeños (Chems, Durbl, Hlth, Money, Shops, Telcm, Utils), porque el hiperparámetro congelado exige 1.000 observaciones por hoja. Esos sectores quedan fuera de su IC.
- Coincide con lo observado en CPZ 1977–2016 (`INFORME_2A.md`, 8 ter, punto 7), donde entrenar por sector empeora de forma significativa: con menos datos por modelo, los patrones comunes a todos los sectores se estiman peor.

Tablas: `results/p9_entrenamiento_por_sector.csv` y `results/p9_entrenamiento_por_sector_detalle.csv`.

### 5 quinquies. Modelos por sector con hiperparámetros adaptados (2018–2021)

`p10_sector_tuning.py`. Se aplican las variantes de `src/12_sector_tuning.py` con lo congelado en el descubrimiento de la variante sp500:
- **A.** Factor de escala compartido: ridge c = 0,1; LightGBM c = 0,1 y num_leaves 31.
- **B.** Rejilla por sector, con el valor modal de cada sector.
- **C.** Bayes empírico, estimado cada año sin elección.

ΔIC dentro del sector frente al modelo común (t):

| Entrenamiento | Modelo | Común (IC) | Por sector, hiperp. comunes | A | B | C (Bayes empírico) |
|---|---|---|---|---|---|---|
| Único | Principal (OLS compuestos) | 0,006 | +0,005 (0,4) | — | — | +0,007 (2,3) |
| Único | Ridge‑46 | 0,014 | −0,013 (−1,5) | −0,014 (−1,2) | −0,015 (−1,6) | −0,014 (−1,3) |
| Único | LightGBM‑46 | 0,014 | +0,002 (0,2) | 0,000 (0,0) | −0,003 (−0,2) | — |
| Anual | Principal | 0,018 | +0,005 (0,4) | — | — | +0,009 (1,9) |
| Anual | Ridge‑46 | 0,013 | +0,002 (0,2) | +0,006 (0,4) | +0,004 (0,4) | +0,008 (0,7) |
| Anual | LightGBM‑46 | 0,014 | 0,000 (0,0) | +0,003 (0,2) | −0,001 (−0,1) | — |

- **Ninguna variante produce una cartera con valor.** El Sharpe neto de la cartera neutral por sector queda entre −0,96 y 0,32. Ningún α es positivo y significativo; el único significativo es negativo (LightGBM con rejilla por sector, reentreno anual, t −2,2).
- **Bayes empírico sobre los compuestos** mejora ligeramente el IC del principal (+0,007 a +0,009, t 1,9–2,3; Sharpe neto 0,12 y 0,32 frente a −0,15 y 0,10), pero:
  - es 1 de 18 comparaciones;
  - el IC resultante (0,012–0,027) sigue sin ser significativo de forma robusta;
  - en CPZ 1977–2016 esta misma variante no mejora al común (ΔIC ≈ 0).
  
  No es evidencia de una mejora real.
- Con las tres variantes el resultado coincide con CPZ: dejar que cada sector tenga su propio modelo, incluso con hiperparámetros adaptados, no mejora al modelo común.

Tabla: `results/p10_sector_hiperparametros.csv`.

### 5 sexies. Experimento Darwinex en el S&P 500 real (2018–2021)

`p11_darwinex.py`, diseño en `data/processed/darwinex/preregistro.json` del proyecto principal (sección 8 quater de `INFORME_2A.md`). Los modelos se entrenan una vez con el universo CPZ completo (2007–2016) y los hiperparámetros congelados del descubrimiento, y se aplican a las características rankeadas dentro del S&P 500. Cartera con bandas (entra en el decil, sale del quintil). Costes base: 8 pb por unidad de turnover y financiación CFD del 1,5 % anual por pata.

| Modelo | IC (t) | % meses IC>0 | Sharpe bruto | Sharpe neto (5 pb, sin financiación) | Sharpe neto base | Sharpe neto pesimista | α FF5+UMD base %/mes (t) |
|---|---|---|---|---|---|---|---|
| OLS‑46 | 0,024 (1,2) | 65 % | 0,32 | 0,26 | 0,01 | −0,29 | −0,49 (−1,2) |
| LightGBM regresión | 0,019 (1,2) | 58 % | 0,32 | 0,24 | −0,07 | −0,44 | −0,34 (−0,9) |
| **LightGBM `rank_xendcg`** (elegido en el descubrimiento) | **0,034 (2,7)** | 67 % | **1,42** | 1,21 | **0,56** | −0,26 | 0,14 (0,6) |
| LightGBM `lambdarank` | 0,018 (1,0) | 56 % | 0,03 | −0,07 | −0,39 | −0,79 | −0,50 (−1,2) |

- **Único IC significativo.** El modelo elegido por la regla prerregistrada es el único de todo el piloto con IC significativo (t 2,7). Su ventaja sobre la regresión viene sobre todo de una volatilidad menor (5,8 % frente a 12 % anual). La diferencia de retorno medio no es significativa (t 0,7).
- **Comisión.** La comisión implícita de Darwinex (0,02 USD/acción) es de 2,3 pb de mediana con los precios reales, por debajo del escenario base.
- **Financiación.** Lo que decide el resultado neto es la financiación del CFD: sin ella el Sharpe neto es 1,21; con un 3 % anual por pata se vuelve negativo.

## 6. Conclusiones

1. **Viabilidad de datos.** Con datos gratuitos (AlgoSeek para precios y EDGAR para fundamentales) se reconstruyen 45 de las 46 características. Además se hace de forma **más limpia que CPZ en lo contable**: point-in-time, con la fecha real de presentación. El coste está en el enlace ticker → CIK, que necesita revisión manual en ~5 % de los valores (reutilización de tickers, holdings).
2. **Resultado económico.** El test ciego 2018–2021 en el S&P 500 real reproduce el holdout de la variante sp500: **las señales de la línea 2.A no baten al mercado entre las grandes empresas después de 2003**, ni con modelos lineales ni con ML. No hay base, con estos datos, para implementar la estrategia en el S&P 500 tal como está especificada.
3. **Qué podría quedar.** Rentabilidad (OP) y reversión a corto plazo son las únicas con IC positivo en el piloto y en el holdout. Ninguna es significativa. Con más historia (2022–2026) se podría contrastar si son una prima pequeña pero real.

## 7. Limitaciones

- Sin solape con CPZ: la construcción se valida indirectamente, con los factores.
- LT_Rev no está disponible y r36_13 solo desde 2020 (falta historia de precios anterior a 2017 o a la entrada en el índice).
- Las etiquetas XBRL no son homogéneas entre empresas: SGA, COGS y deuda a corto tienen huecos sistemáticos en financieras y eléctricas.
- Sin capitalización en el 2 % de las filas (empresas con varias clases o bancos supervisados por la FDIC).
- Universo: los miembros reales del índice frente a los 500 mayores por LME del entrenamiento. Es una diferencia pequeña en capitalización, pero no idéntica.
- 48 meses de test: potencia baja para IC < 0,03.

## 8. Siguiente paso posible

Extender el test a 2022–2026. Faltarían:
- precios diarios gratuitos (yfinance o Stooq);
- la composición histórica del S&P 500 desde 2022 (lista de cambios de Wikipedia).

EDGAR ya cubre esos años. Eso duplicaría la muestra del test ciego y permitiría contrastar las primas pequeñas de rentabilidad y reversión.

## 9. Reproducibilidad

```
pilot/src/p1_market.py           # panel mensual y 14 características de mercado (AlgoSeek)
pilot/src/p2_edgar_download.py   # ticker->CIK y companyfacts (requiere EDGAR_IDENTITY en pilot/.env)
pilot/src/p2b_names.py           # nombres históricos, correcciones y enlaces manuales (documentados)
pilot/src/p2c_recover_ciks.py    # CIK por nombre, validados con companyfacts
pilot/src/p2d_submissions.py     # fechas reales de presentación de los 10-K
pilot/src/p3_fundamentals.py     # registros anuales point-in-time y acciones en circulación
pilot/src/p4_characteristics.py  # las 46 características, rango mensual, imputación
pilot/src/p5_blind_test.py       # modelos congelados (sp500) y test ciego 2018-2021
pilot/src/p6_validation.py       # validación frente a factores publicados
pilot/src/p7_walkforward.py      # robustez: reentrenamiento anual con datos del piloto
pilot/src/p8_sectors.py          # resultados por sector (SIC de EDGAR -> FF12)
pilot/src/p9_sector_training.py  # modelos entrenados por sector frente al modelo común
pilot/src/p10_sector_tuning.py   # modelos por sector con hiperparámetros adaptados (A, B, C)
pilot/src/p11_darwinex.py       # experimento Darwinex: rank_xendcg/lambdarank, bandas y costes CFD
```

`pilot/.env` (identidad de contacto para la SEC) y `pilot/data/` no se versionan.
