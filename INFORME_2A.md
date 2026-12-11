# TFM · Línea 2.A — Descubrimiento de factores cross-seccionales con machine learning

**Memoria de resultados** · Panel de Chen, Pelger y Zhu (46 características, acciones de EE. UU., 1967–2016)
Descubrimiento: 1967–2003 (OOS del walk-forward: 1977–2003) · Holdout: 2004–2016, ejecución única.

Todas las cifras proceden de `results/tables/` y las figuras de `results/figures/`. El código está en `src/` y se ejecuta en el orden del `README.md`.

---

## 0. Resumen

1. **Cribado (fase 1).** 31 de las 46 características predicen el rango del retorno del mes siguiente con el signo de su hipótesis (|t| NW ≥ 2 o BH < 5 %). Tres son significativas **contra** su hipótesis: Spread, AT y LME. Ocurre porque el IC por rangos y el spread medio Q5−Q1 discrepan en las acciones pequeñas y volátiles, que tienen la media alta y la mediana baja.
2. **Redundancia (fase 2).** Las 31 se agrupan en 11 clusters (ARI = 0,67 frente a los temas JKP). **9 superan el clustered MDA** frente a compuestos sombra: reversión, momentum, SUV, bajo riesgo, rentabilidad, value, emisión neta, inversión y D2A.
3. **Régimen (fase 3).** Ninguna de las 5 hipótesis prerregistradas (Cooper et al., Daniel‑Moskowitz, Nagel, Frazzini‑Pedersen) pasa el filtro. Todas tienen el signo esperado, pero ninguna llega a |t| ≥ 2 ni al percentil 95 de las sombras circulares. El resultado nulo queda documentado y no se añade ningún régimen.
4. **Modelos (fase 4).**
   - Sobre los 9 compuestos, la relación es **lineal**: ningún escalón de la escalera FM → OLS → ridge → LightGBM mejora el IC de forma significativa (LightGBM frente a ridge: ΔIC = +0,001, t = 1,0).
   - Sobre las **46 características**, LightGBM sí mejora con claridad: IC 0,110 frente a 0,100, t = 5,8. Por la regla fijada, se usa el EBM solo en este conjunto. El EBM capta una parte pequeña de la mejora (ΔIC +0,003 frente a ridge, t = 2,1). El resto se debe a **interacciones**, que solo captan los árboles.
5. **Catálogo SHAP.** 12 características son **robustas**: signo y monotonía constantes en los 6 subperiodos, por encima de las sombras y con el mismo signo en el holdout. Son ST_REV, SUV, r12_2, r12_7, CF2P, NI, OP, RNA, BEME, DPI2A, PCM e Investment.
6. **Holdout 2004–2016** (modelo principal, OLS agrupada sobre compuestos):
   - IC = 0,066 (t = 7,1), un **33 % menos** que en el descubrimiento. El signo se mantiene; la guía espera una caída del 30–50 %.
   - Sharpe neto del long-short = 0,62 (1,68 en el descubrimiento).
   - α frente a FF5+UMD = 0,94 %/mes (t = 3,0).
   - LightGBM‑46: IC = 0,078, Sharpe neto = 0,92, α = 1,37 %/mes (t = 3,5).
   - En ambos casos el alfa del holdout **vive en la mitad pequeña** del universo: en la mitad grande t ≤ 1,6.
7. **Factor nuevo.** Solo el cluster **SUV** (volumen no explicado estandarizado, Garfinkel 2009) tiene α con t ≥ 3 frente a FF5+UMD en el descubrimiento (5,5) **y** en el holdout (3,0). No es nuevo en la literatura, pero no lo explican los factores de Fama‑French.
8. **¿Bate al mercado?**
   - En 1977–2003 sí: el long-short supera al Mkt‑RF (proxy del S&P 500) con ΔSharpe = +1,2, p = 0,004 en el test de Ledoit‑Wolf.
   - En el holdout el Sharpe del long-short (0,62) es similar al del mercado (0,54; p = 0,92).
   - Sí mejora al mercado como *overlay* (mercado + LS: Sharpe 1,13 frente a 0,54).
   - Bate con significación al momentum (UMD) en el holdout (p = 0,02).

---

## 1. Datos y preparación (fase 0)

| Fuente | Uso |
|---|---|
| Chen‑Pelger‑Zhu (vía `data/equities/firm_characteristics` del repo de S. Jansen) | Panel de 1.218.555 observaciones acción‑mes y 14.174 empresas. Entre 430 (1967) y 2.826 acciones por mes, con mediana de 2.185. |
| Ken French | FF5 (2×3), UMD, ST_Rev, FF3 diario (volatilidad de mercado), 49 industrias |
| AQR | QMJ, BAB, HML‑Devil |
| JKP (Jensen, Kelly y Pedersen) | 13 temas y 153 factores de EE. UU. (VW): referencia de clusters y comparación |
| Chen‑Zimmermann (Open Source AP, release 2025.10) | Carteras long-short de 212 señales publicadas, usadas como distribución de referencia |
| FRED | BAA − AAA (diferencial de crédito, variable de régimen) |

**Comprobaciones** (`f0_*.csv` y `f7_tests_integridad.csv`):
- Las características vienen en rango uniforme en [−0,5; 0,5] por fecha, sin huecos. CPZ solo incluyen acciones con las 46 características, así que no hace falta indicador de faltante.
- El `ret` de la fila *t* es el retorno **del mes t**, y las características son las conocidas al cierre de *t−1*. Se ha comprobado de dos formas:
  - el `ret` de *t* reaparece como `ST_REV` en *t+1* (ρ = 0,9999), así que no hay look‑ahead;
  - el spread de r12_2 correlaciona 0,86 con UMD **del mismo mes**, frente a −0,09 y −0,02 con los meses adyacentes; lo mismo ocurre con ST_Rev y HML.
- **Objetivo**: rango estandarizado del retorno por fecha (para entrenar y evaluar) y retorno desmediado (prima en %). **Pesos 1/N(t)**. **N efectivo = meses**: todas las t son de Newey‑West sobre series mensuales.
- **Test anti look‑ahead** (apartado 7 de la guía): se recorta el panel en 1995‑06 y se recalcula. Compuestos, z‑scores de régimen y predicciones walk‑forward (ridge y FM) salen **idénticos** antes del corte (max|Δ| = 0).

**Hipótesis prerregistradas** (`f0_hipotesis_prerregistradas.csv`): signo esperado y tema JKP de las 46 características, con referencia bibliográfica, escritos antes del cribado. Tres no tienen prior claro y se contrastan de forma bilateral: D2A, Lev y r2_1.

---

## 2. Fase 1 · Cribado univariante (1967–2003)

Tabla completa: `f1_cribado_46.csv`. Figuras: `f1_ic_medio.png` y `f1_q5q1_acumulado.png`.

| | Nº |
|---|---|
| Pasan (\|t\| ≥ 2 con signo esperado o p_BH < 0,05) | **31** |
| Significativas contra la hipótesis | 3 (Spread, AT, LME) |
| No significativas | 12 |

Las más fuertes, con el IC medio y su t de Newey‑West:

| Característica | IC | t |
|---|---|---|
| ST_REV | −0,055 | −11,2 |
| SUV | +0,031 | 9,7 |
| r12_2 | +0,054 | 9,6 |
| E2P | +0,045 | 9,6 |
| r12_7 | +0,045 | 9,3 |
| D2P | +0,041 | 9,2 |
| Resid_Var | −0,066 | −8,9 |
| Variance | −0,066 | −8,8 |

Todas mantienen el signo en las 4 décadas.

**Hallazgo metodológico relevante.** El IC de Spearman y el spread Q5−Q1 equiponderado (en medias) **no siempre coinciden**:
- **Tamaño (LME).** IC +0,033: las grandes tienen mejor retorno *mediano*. Pero Q5−Q1 = −1,16 %/mes: las pequeñas tienen mejor retorno *medio*.
- **Volatilidad y rentabilidad.** Pasa lo mismo: IC significativo, pero el spread en medias es plano o de signo contrario.

La causa es la asimetría positiva de las acciones pequeñas y volátiles. El objetivo en rango, que fija la guía, premia ordenar bien la mediana. La cartera, en cambio, cobra la media. Esto explica que el clúster de bajo riesgo tenga el mayor IC y aun así un spread en % nulo (sección 5.1).

**Control de tamaño.** La ordenación doble por terciles de LME conserva un spread significativo en el tercil grande (|t| ≥ 1,65 con el mismo signo) para 15 características: ST_REV, SUV, r12_2, r12_7, CF2P, CF, NI, BEME, Q, S2P, DPI2A, NOA, Investment, D2A y PROF.

---

## 3. Fase 2 · Redundancia y clustered MDA

Figuras: `f2_correlaciones.png`, `f2_dendrograma.png` y `f2_mda.png`. Tabla: `f2_clusters_mda.csv`.

- **Correlación.** Se usa la correlación transversal media de Spearman del periodo de descubrimiento, **alineada con el signo** de la hipótesis.
- **Distancia** (1 − ρ alineado)/2. Elegirla fue deliberado. Con |ρ| se mezclan value y rentabilidad, que con el signo alineado son opuestas y se anulan al promediarlas en un compuesto.
- **Corte.** Se elige entre k = 8 y 12 el que maximiza la coherencia con los 13 temas JKP: k = 11, con ARI = 0,67.

| Cluster | Miembros | IC compuesto | IC mejor miembro | Importancia MDA | t NW | Décadas + | ¿Sobrevive? |
|---|---|---|---|---|---|---|---|
| short_term_reversal[ST_REV] | ST_REV | 0,055 | 0,055 | 0,0349 | 9,8 | 3/3 | ✔ |
| momentum[r12_2] | r12_2, r12_7, Rel2High | 0,052 | 0,055 | 0,0182 | 7,6 | 3/3 | ✔ |
| low_risk[D2P] | Beta, D2P, IdioVol, MktBeta, Resid_Var, Variance | 0,065 | 0,066 | 0,0122 | 4,2 | 3/3 | ✔ |
| momentum[SUV] | SUV | 0,031 | 0,031 | 0,0119 | 12,3 | 3/3 | ✔ |
| profitability[CF] | CF, OP, PCM, PM, RNA, ROA, ROE | 0,032 | 0,031 | 0,0063 | 4,9 | 3/3 | ✔ |
| value[E2P] | BEME, CF2P, E2P, Q, S2P | 0,034 | 0,045 | 0,0056 | 4,1 | 3/3 | ✔ |
| investment[DPI2A] | DPI2A, Investment, NOA | 0,0095 | 0,010 | 0,0013 | 4,1 | 3/3 | ✔ |
| value[NI] | NI | 0,030 | 0,030 | 0,0010 | 2,7 | 3/3 | ✔ |
| investment[D2A] | D2A | 0,010 | 0,010 | 0,0007 | 2,8 | 3/3 | ✔ |
| low_leverage[Lev] | Lev | 0,017 | 0,017 | 0,0002 | 1,0 | 2/3 | ✘ |
| quality[PROF] | CTO, PROF | 0,013 | 0,013 | 0,0000 | 0,0 | 2/3 | ✘ |
| *sombras (3)* | — | — | — | ≈ 0 | — | — | p95 = 0,0001 |

Cómo se calcula el MDA:
- Modelo: ridge sobre los compuestos más 3 compuestos sombra, con walk‑forward anual, ventana de 10 años, purga de 1 mes y pesos 1/N(t).
- Cada compuesto se permuta 20 veces dentro de cada fecha, y la importancia es la caída del IC.
- El IC base del ridge es 0,098, con t = 17,5.

Contraste con las hipótesis:
- Momentum, value, rentabilidad, inversión y reversión son **replicaciones** de factores conocidos.
- SUV, NI y D2A no forman parte de FF5+UMD; su novedad se juzga con el spanning (sección 5.4).

---

## 4. Fase 3 · Régimen (solo con hipótesis previa)

Tabla: `f3_filtro_regimen.csv`. Figura: `f3_b_acumulado.png`.

El filtro es b(t) = a + γ·R(t−1), con R conocida al formar la cartera, z‑score expansivo y errores NW. La referencia de azar son 500 sombras circulares con desplazamiento ≥ 36 meses.

| Cluster | R | Signo esperado | γ (%/mes por σ) | t NW | Percentil vs. sombras | ¿Indicio? |
|---|---|---|---|---|---|---|
| momentum[r12_2] | Estado de mercado (24 m) | + (Cooper et al., 2004) | +0,16 | 1,26 | 0,93 | No |
| momentum[r12_2] | Volatilidad de mercado | − (Daniel y Moskowitz, 2016) | −0,27 | −1,39 | 0,88 | No |
| reversión[ST_REV] | Volatilidad de mercado | + (Nagel, 2012) | +0,41 | 1,79 | 0,95 | No (al límite) |
| reversión[ST_REV] | Dispersión transversal | + (Nagel, 2012) | +0,15 | 1,02 | 0,87 | No |
| low_risk[D2P] | Diferencial BAA−AAA | − (Frazzini y Pedersen, 2014) | −0,02 | −0,08 | 0,39 | No |

Las 5 hipótesis tienen el signo previsto, pero ninguna pasa el filtro. Por la regla de la guía no se pasa a M1 frente a M3, y el modelo final no incluye régimen. Con 27 años y pocos episodios de crisis, la potencia es baja. La pareja reversión × volatilidad, en el percentil 94,8, es la más prometedora para una ampliación con prerregistro.

---

## 5. Fase 4 · Modelo conjunto y valor incremental

### 5.1 Fama‑MacBeth multivariante (1967–2003)

Tabla: `f4_fama_macbeth_multivariante.csv`.

La regresión mensual del retorno incluye 6 controles: tamaño, value, rentabilidad, inversión, momentum 12‑2 y reversión. Cada compuesto se recalcula **sin** los miembros que ya son controles.

| Compuesto (sin controles) | t (rango) | t (retorno %) |
|---|---|---|
| momentum[SUV] | **18,0** | **15,7** |
| low_risk[D2P] | 5,7 | −0,4 |
| profitability[CF] (sin OP) | 5,8 | 3,3 |
| value[NI] | 5,3 | 4,8 |
| investment[DPI2A] (sin Investment) | 4,6 | 5,6 |
| momentum (r12_7, Rel2High) | 3,9 | 4,0 |
| value[E2P] (sin BEME) | 3,1 | 1,5 |
| investment[D2A] | 2,8 | 4,6 |

Todos los compuestos sobreviven a los controles en rango. En % sobreviven todos salvo bajo riesgo y value[E2P]. Bajo riesgo vuelve a mostrar el patrón mediana‑media de la sección 2.

### 5.2 Escalera fuera de muestra (OOS 1977–2003)

Tablas: `f4_escalera_y_carteras.csv` y `f4_delta_ic_escalones.csv`. Figura: `f4_acumulados.png`.

La configuración común es la misma en todos los modelos:
- mismo panel, pesos 1/N(t);
- walk‑forward anual con ventana de 10 años y purga de 1 mes;
- hiperparámetros elegidos solo con los 2 últimos años de cada ventana.

| Modelo | IC | t NW | ICIR anual | LS bruto %/mes | Sharpe bruto | Sharpe neto (10 pb) | Turnover | α FF5+UMD %/mes (t) | Sharpe neto, mitad grande |
|---|---|---|---|---|---|---|---|---|---|
| 1 FM‑Lewellen (compuestos) | 0,098 | 17,3 | 3,85 | 2,72 | 1,92 | 1,71 | 2,93 | 2,02 (8,9) | 1,22 |
| **2 OLS agrupada (compuestos)** | 0,098 | 17,3 | 3,83 | 2,69 | 1,88 | 1,68 | 2,85 | 1,96 (8,9) | 1,27 |
| 3 Ridge (compuestos) | 0,098 | 16,3 | 3,58 | 2,56 | 1,71 | 1,53 | 2,70 | 1,81 (8,1) | 1,18 |
| 4 LightGBM (compuestos) | 0,099 | 18,3 | 4,09 | 3,13 | 2,37 | 2,16 | 2,84 | 2,50 (12,3) | 1,35 |
| Random forest (compuestos) | 0,098 | 16,6 | 3,72 | 2,71 | 1,84 | 1,65 | 2,80 | 1,99 (9,2) | 1,20 |
| OLS agrupada (46) | 0,100 | 19,1 | 4,18 | 2,63 | 1,84 | 1,66 | 2,58 | 2,12 (8,9) | 1,42 |
| Ridge (46) | 0,100 | 17,6 | 3,93 | 2,36 | 1,55 | 1,40 | 2,41 | 1,87 (6,7) | 1,35 |
| **LightGBM (46)** | **0,110** | **23,0** | **5,03** | **3,73** | **2,76** | **2,57** | 2,63 | **3,16 (14,5)** | **1,73** |
| EBM (46) | 0,103 | 20,6 | 4,48 | 2,99 | 1,98 | 1,81 | 2,58 | 2,31 (9,6) | 1,43 |

| Escalón | ΔIC | t NW | ¿Se sube? |
|---|---|---|---|
| FM → OLS agrupada (compuestos) | +0,0004 | 0,7 | Comprobación: corr(pred) = 0,995, deben coincidir |
| OLS → ridge (compuestos) | −0,0001 | −0,1 | No |
| Ridge → LightGBM (compuestos) | +0,0013 | 1,0 | No |
| Ridge → RF (compuestos) | −0,0003 | −0,3 | No |
| OLS (46) → LightGBM (46) | +0,0102 | 7,3 | **Sí** |
| Ridge (46) → LightGBM (46) | +0,0105 | 5,8 | **Sí** |
| Ridge (46) → EBM (46) | +0,0031 | 2,1 | Sí, al límite |
| LightGBM (46) → EBM (46) | −0,0074 | −7,9 | No |
| LightGBM (compuestos) → LightGBM (46) | +0,0112 | 6,5 | **Sí** |

**Lectura.**
- **Sobre los compuestos la no linealidad no aporta.** Por la regla de la escalera, el **modelo principal es la OLS agrupada sobre los compuestos**, fijado antes de abrir el holdout.
- **Sobre las 46 características LightGBM sí aporta, y mucho** (t = 5,8–7,3). La mejora no está en curvaturas individuales: el EBM, que es aditivo, solo recupera ≈ 30 %. Viene de **interacciones entre características**, que los compuestos lineales destruyen.
- **Regla de uso del EBM.** Se acordó usar el EBM solo si LightGBM es claramente mejor que la regresión lineal y que ridge (ΔIC con t ≥ 2 frente a ambos). La regla se evalúa por conjunto:
  - en los compuestos **no se cumple** (t = 1,3 y 1,0) y no se usa EBM;
  - en las 46 **sí se cumple** (t = 7,3 y 5,8).

### 5.3 Valor de cada cluster (con y sin)

Tabla: `f4_valor_cluster_loo.csv`.

| Cluster | ΔIC ridge (t) | ΔIC LightGBM (t) |
|---|---|---|
| reversión | +0,0200 (5,1) | +0,0214 (6,1) |
| momentum[r12_2] | +0,0082 (3,4) | +0,0071 (3,2) |
| SUV | +0,0068 (6,4) | +0,0062 (6,5) |
| profitability[CF] | +0,0034 (4,1) | +0,0025 (3,8) |
| value[E2P] | +0,0028 (2,6) | +0,0023 (2,8) |
| investment[DPI2A] | +0,0007 (3,0) | +0,0010 (3,8) |
| value[NI] | +0,0005 (2,4) | +0,0008 (2,6) |
| low_risk[D2P] | +0,0024 (0,9) | +0,0017 (0,8) |
| investment[D2A] | +0,0002 (0,8) | −0,0001 (−0,2) |

7 de los 9 clusters aportan valor incremental significativo en los dos modelos. Bajo riesgo y D2A no aportan una vez están los demás: bajo riesgo queda absorbido por la reversión y la rentabilidad.

### 5.4 SHAP: catálogo de factores robustos

Tablas: `f4_shap_estabilidad_comp.csv`, `f4_shap_estabilidad_char46.csv` y `f4_ridge46_signos_por_año.csv`. Figuras: `f4_shap_comp.png` y `f4_shap_char46.png`.

SHAP se calcula solo en el GBM, cuyo IC OOS es significativo. Los subperiodos son 1977‑81, 82‑86, 87‑91, 92‑96, 97‑00 y 01‑03. La dependencia SHAP se mide por deciles de la variable.

Una variable es **robusta** si cumple las tres condiciones:
- el mismo signo en 6/6 subperiodos;
- un efecto monótono (|ρ| de los deciles ≥ 0,9) en 6/6 subperiodos;
- un |SHAP| medio por encima del percentil 95 de 3 sombras por permutación.

- **Compuestos (5 de 9 robustos):** reversión, bajo riesgo, momentum, SUV y rentabilidad. Value[E2P] es monótono en 5/6; NI, DPI2A y D2A tienen el signo estable pero la forma no es monótona.
- **46 características (14 de 46 robustas en descubrimiento):** ST_REV, SUV, r12_2, r12_7, CF2P, r2_1, NI, BEME, OP, DPI2A, Investment, PCM, RNA y C. En el holdout mantienen el signo **13 de 14**; C (caja/activos) lo pierde.

### 5.5 Spanning por cluster (¿factor nuevo?)

Tabla: `f8_spanning_por_cluster.csv`. Cartera long-short por deciles de cada compuesto, neta de costes, contra FF5+UMD.

| Cluster | α desc. %/mes (t) | α holdout %/mes (t) | ¿Nuevo (t ≥ 3)? |
|---|---|---|---|
| **momentum[SUV]** | 1,22 (**5,5**) | 0,67 (**3,0**) | **Sí, en ambos periodos** |
| reversión[ST_REV] | 2,99 (7,2) | 0,64 (1,8) | Solo en descubrimiento. No es nuevo: es el factor ST_Rev conocido. |
| investment[DPI2A] | 1,25 (6,2) | 0,40 (1,3) | Solo en descubrimiento |
| value[NI] | 0,56 (4,4) | 0,71 (2,8) | Solo en descubrimiento (en el holdout, t = 2,8) |
| investment[D2A] | 0,43 (2,8) | 0,03 (0,2) | No |
| momentum[r12_2], low_risk, profitability, value[E2P] | Negativo o nulo (t entre −2,4 y −0,1) | Nulo, salvo value[E2P] (0,38; t = 2,1) | No: los explican UMD, RMW y HML (R² 0,57–0,69) |

### 5.6 Sobreajuste: DSR y PBO

Tablas: `f4_dsr_disc.csv` y `f4_pbo_disc.json`. El registro de intentos es `results/trial_registry.csv` con `trial_returns.parquet`.

- **Registro.** 64 intentos con serie mensual OOS: los 46 spreads del cribado y todos los modelos con sus versiones de mitad grande. N efectivo = 53,3, por la correlación media entre intentos.
- **DSR.** El Sharpe máximo esperado bajo H0 es 1,67 anual. LightGBM‑46 da **DSR = 0,999** y LightGBM sobre compuestos 0,964; ambos superan el umbral de 0,95. La OLS agrupada sobre compuestos da DSR = 0,51 (Sharpe neto 1,68): no supera el umbral con este conjunto tan exigente de intentos.
- **PBO (CSCV, 16 bloques, 12.870 combinaciones).** Sale 0,00 con todos los intentos y también solo con los modelos. El mejor dentro de muestra, LightGBM‑46, queda por encima de la mediana fuera de muestra en todas las particiones.
  - *Cautela*: un PBO bajo indica que la elección *entre estos intentos* no está sobreajustada. No cubre decisiones de diseño no registradas, como el panel, el universo o el horizonte.

---

## 6. Fase 5 · Holdout 2004–2016 (una única ejecución, todo congelado)

Tablas: `f5_holdout.csv` y `f5_shap_holdout_check.csv`.

Quedan congelados los clusters, los signos, los supervivientes, la especificación y los hiperparámetros (los modales del descubrimiento) y la cartera: deciles equiponderados, 10 pb. El modelo principal se fijó con la regla de la escalera antes de abrir el holdout.

| Modelo | IC (t) | Encogimiento IC | Sharpe neto | Encog. Sharpe | α FF5+UMD %/mes (t) | α mitad grande (t) | PSR(0) | DSR (solo holdout) |
|---|---|---|---|---|---|---|---|---|
| **OLS agrupada (compuestos), PRINCIPAL** | 0,066 (7,1) | 33 % | 0,62 | 63 % | **0,94 (3,0)** | 0,30 (1,3) | 0,97 | 0,88 |
| FM‑Lewellen (compuestos) | 0,067 (7,3) | 31 % | 0,60 | 65 % | 0,97 (3,1) | 0,30 (1,3) | 0,96 | 0,86 |
| LightGBM (compuestos) | 0,071 (8,4) | 29 % | 0,63 | 71 % | 0,89 (2,5) | 0,20 (0,8) | 0,97 | 0,88 |
| **LightGBM (46)** | **0,078 (9,6)** | 29 % | **0,92** | 64 % | **1,37 (3,5)** | 0,47 (1,6) | 1,00 | 0,97 |
| EBM (46) | 0,068 (8,6) | 34 % | 0,56 | 69 % | 0,82 (1,9) | 0,06 (0,2) | 0,96 | 0,84 |
| Ridge / OLS (46) | 0,065 (7,7) | 35 % | 0,38 | 73–77 % | 0,53 (1,5) | ≈ 0 | 0,89 | 0,68 |

**Lectura.**
- **El IC se mantiene muy significativo** en los 9 modelos (t entre 7 y 9,6). El encogimiento del 29–35 % cae dentro del rango que anticipa la guía, y el signo no cambia en ningún modelo.
- **La cartera se deteriora más que el IC.** El Sharpe neto cae un 60–77 % y el drawdown máximo llega a −61 %.
  - Casi todo el daño se concentra en **abril de 2009** (−31,5 % en un mes; −55 % en el año 2009). Es el rebote "basura" tras la crisis, que también hundió al UMD (−34 % ese mes).
  - La estrategia gana +77 % en 2008: es la exposición conocida de momentum y bajo riesgo a los cambios de régimen, que la fase 3 no logró anticipar con significación.
- **Alfa.** El alfa del modelo principal (t = 3,0) y el de LightGBM‑46 (t = 3,5) superan el umbral de "factor nuevo". En la **mitad grande no son significativos**: en 2004–2016 la prima se concentra en las acciones pequeñas, donde los costes reales superan los 10 pb supuestos.
- **DSR del holdout.** Se calcula de dos formas:
  - *Exigente*: el umbral es el Sharpe máximo esperado entre los 62 intentos del descubrimiento (1,71 anual). Ningún modelo lo supera en el holdout, con DSR ≈ 0.
  - *Solo holdout*: la multiplicidad son los 9 modelos evaluados. LightGBM‑46 da 0,97 y la OLS principal 0,88.
- **SHAP en el holdout.** 13 de las 14 variables robustas conservan el signo; 11 conservan además la forma monótona (|ρ| de deciles ≥ 0,9). SUV, ST_REV, r12_2, r12_7, r2_1, OP, CF2P y RNA tienen ρ de ±1. DPI2A mantiene el signo pero pierde la monotonía (ρ = −0,28), Investment queda al límite (−0,88) y C cambia de signo.

---

## 7. Comparación con factores conocidos (IC y Sharpe)

Tablas: `f6_comparacion_IC.csv`, `f6_comparacion_Sharpe.csv` y `f6_ledoit_wolf.csv`. Figura: `f6_sharpe_comparado.png`.

### 7.1 IC medio y estabilidad

Las características conocidas se miden en el mismo panel, orientadas según su hipótesis.

| Señal | IC 77‑03 (t) | % meses IC>0 | % ventanas 36 m IC>0 | IC 04‑16 (t) | % ventanas 36 m IC>0 (04‑16) |
|---|---|---|---|---|---|
| **Modelo principal (OLS, compuestos)** | **0,098 (17,3)** | 88 % | 100 % | **0,066 (7,1)** | 100 % |
| **LightGBM (46)** | **0,110 (23,0)** | 92 % | 100 % | **0,078 (9,6)** | 100 % |
| Beta de mercado (MktBeta, −) | 0,020 (2,6) | 57 % | 72 % | 0,020 (1,8) | 82 % |
| Tamaño (LME, −) | −0,032 (−4,6) | 39 % | 9 % | −0,048 (−6,5) | 0 % |
| Value (BEME, +) | 0,019 (3,3) | 54 % | 82 % | −0,006 (−1,1) | 19 % |
| Momentum 12‑2 (+) | 0,056 (8,7) | 73 % | 100 % | 0,035 (3,3) | 87 % |
| Rentabilidad operativa (+) | 0,033 (6,9) | 72 % | 100 % | 0,042 (8,3) | 100 % |
| Inversión (−) | 0,004 (1,0) | 50 % | 59 % | −0,020 (−3,6) | 0 % |
| Reversión 1 mes (−) | 0,046 (8,9) | 76 % | 100 % | 0,015 (2,2) | 91 % |
| SUV (+) | 0,029 (8,6) | 75 % | 93 % | 0,016 (4,3) | 96 % |

El IC combinado casi duplica al de la mejor característica individual y es **positivo en el 100 % de las ventanas de 36 meses** en ambos periodos. Value e inversión prácticamente desaparecen en 2004–2016, en línea con McLean y Pontiff (2016). Rentabilidad y SUV se mantienen.

### 7.2 Sharpe anualizado

El long-short del modelo es neto de 10 pb.

| Serie | 1977–2003 | 2004–2016 |
|---|---|---|
| **Modelo principal (OLS compuestos), LS neto** | **1,68** | **0,62** |
| **LightGBM (46), LS neto** | **2,57** | **0,92** |
| Mercado + overlay LS (principal) | 1,94 | 1,13 |
| Pata larga del modelo − RF (decil superior EW) | 1,00 | 0,83 |
| **Mercado Mkt‑RF (proxy S&P 500)** | 0,46 | 0,54 |
| UMD | 0,74 | 0,03 |
| HML / RMW / CMA / SMB | 0,48 / 0,49 / 0,67 / 0,29 | 0,14 / 0,63 / 0,12 / 0,24 |
| ST_Rev | 0,51 | 0,01 |
| AQR QMJ / BAB / HML‑Devil | 0,76 / 0,99 / 0,27 | 0,48 / 0,77 / 0,17 |
| JKP calidad / momentum / value / bajo riesgo | 0,75 / 0,51 / 0,38 / 0,14 | 0,52 / 0,05 / 0,43 / 0,18 |
| Chen‑Zimmermann: mediana de las señales publicadas (179 con historia completa en 1977‑2003; 207 en 2004‑2016) | 0,59 | 0,30 |
| Chen‑Zimmermann: percentil 90 | 1,37 | 0,87 |
| % de señales CZ con Sharpe < modelo principal | 94 % | 76 % |

### 7.3 Test de Ledoit‑Wolf (ΔSharpe anual, p)

| Frente a | Principal 77‑03 | Principal 04‑16 | LightGBM‑46 77‑03 | LightGBM‑46 04‑16 |
|---|---|---|---|---|
| Mercado (S&P 500) | +1,23 (0,004) | +0,07 (0,92) | +2,11 (<0,001) | +0,38 (0,59) |
| UMD | +0,94 (0,003) | +0,59 (**0,024**) | +1,83 (<0,001) | +0,89 (**0,002**) |
| AQR QMJ | +0,92 (<0,001) | +0,13 (0,64) | +1,81 (<0,001) | +0,44 (0,15) |
| AQR BAB | +0,69 (0,038) | −0,15 (0,79) | +1,58 (<0,001) | +0,15 (0,80) |

**¿Bate al S&P 500?**
- En el descubrimiento OOS, sí y con significación.
- En el holdout el long-short neutral tiene un Sharpe algo mayor que el mercado (0,62–0,92 frente a 0,54), pero **no significativamente distinto**.
- Como complemento sí mejora: mercado + overlay da Sharpe 1,13. La pata larga sola tiene α CAPM = 0,40 %/mes (t = 3,1), aunque es equiponderada y con sesgo a pequeñas.
- Frente al momentum, el modelo es claramente superior en ambos periodos.

---

## 8. Catálogo final de factores (entregable)

Tabla completa con el motivo de cada decisión: `f8_catalogo_46.csv`.

| Decisión | Nº | Características |
|---|---|---|
| **ROBUSTA**: cribado ✔, cluster sobrevive al MDA ✔, SHAP 6/6 ✔, signo en holdout ✔ | **12** | ST_REV, SUV, r12_2, r12_7, CF2P, NI, OP, RNA, BEME, DPI2A, PCM, Investment |
| Condicional: no pasa el cribado univariante, pero su SHAP es estable | 2 | r2_1 (confirmada en holdout); C (pierde el signo en holdout) |
| Superviviente vía cluster, redundante individualmente | 16 | E2P, D2P, Resid_Var, Variance, IdioVol, CF, ROA, PM, Rel2High, ROE, Beta, MktBeta, Q, NOA, D2A, S2P |
| Redundante: pasa el cribado, pero su cluster no supera el MDA | 3 | Lev, PROF, CTO |
| Descartada | 13 | Spread, AT y LME (contradicen su hipótesis); SGA2S, ATO, FC2Y, OL, r36_13, A2ME, AC, LT_Rev, OA y LTurnover (no significativas) |

**Interpretación económica del catálogo robusto.** Son replicaciones de las familias documentadas:
- reversión a corto plazo;
- momentum (12‑2 e intermedio);
- value (CF2P y BEME);
- emisión neta (NI);
- rentabilidad (OP, RNA, PCM);
- inversión (DPI2A, Investment).

Aporta además un factor menos conocido, **SUV**, con:
- el mayor t en Fama‑MacBeth con controles (18,0);
- α con t ≥ 3 frente a FF5+UMD en los dos periodos;
- la curva SHAP más estable de todo el estudio.

Es el mejor candidato a "factor nuevo" respecto al modelo de Fama‑French.

---

## 8 bis. Robustez: universo comparable al S&P 500 (top 500 por capitalización)

Detalle completo en `variants/sp500/INFORME_SP500.md`. Es el mismo pipeline, restringido cada mes a las 500 acciones de mayor capitalización (LME), con las características re‑rankeadas dentro de ese subuniverso. Se ejecutó después de ver el holdout del universo completo, así que su holdout no es ciego.

| | Universo completo | Top 500 |
|---|---|---|
| Pasan el cribado / clusters supervivientes | 31 / 9 | 21 / 5 |
| IC OOS 1977–2003 (principal) | 0,098 (t 17,3) | 0,061 (t 8,5) |
| Sharpe neto 1977–2003 (principal) | 1,68 | 1,00 |
| **IC holdout 2004–2016 (principal)** | 0,066 (t 7,1) | **0,012 (t 1,2)** |
| **Sharpe neto holdout (principal / LightGBM‑46)** | 0,62 / 0,92 | **−0,08 / −0,14** |
| α FF5+UMD holdout (principal) | 0,94 %/mes (t 3,0) | −0,30 %/mes (t −1,0) |
| SUV: α en el holdout | 0,67 %/mes (t 3,0) | −0,40 %/mes (t −2,4) |

Entre las grandes empresas las señales funcionaron hasta 2003, con la mitad de IC. En 2004–2016 **desaparecen**: ningún modelo tiene IC significativo y ninguno bate al mercado. Por tanto, el resultado del holdout principal, incluido el de SUV como candidato a factor nuevo, **depende de las acciones pequeñas**. Entre las grandes, la no linealidad que aporta LightGBM es de forma, no de interacciones: el EBM recoge casi toda la mejora.

## 8 ter. Consideraciones sectoriales (sectores inferidos)

Código: `src/09_sectors.py`. Tablas `f9_*` en `results/tables/` (universo completo) y en `variants/sp500/results/tables/` (top 500). Es un análisis añadido después del holdout, así que sus resultados del holdout son descriptivos.

### Inferencia del sector

El panel CPZ no trae SIC ni PERMNO, así que el sector se **infiere** en dos pasos.

**1. Reenlace de identificadores.** El id anónimo cambia en los cortes de tensor (1986→1987 y 1991→1992). Se reenlaza con asignación óptima (algoritmo húngaro) sobre:
- las 31 características que cambian despacio;
- el retorno de diciembre, que reaparece en enero como ST_REV.

Validado en 5 cambios de diciembre a enero *dentro* de un tensor, donde se conoce la respuesta: precisión del 99,9–100 % conservando el 99 % de las empresas. En los cortes reales se enlaza el 98,6 % de las acciones.

**2. Sector por comovimiento.** Cada mes *t* se usan los retornos de *t−60* a *t−1* (mínimo 24 meses), en exceso del mercado. Se calcula su correlación con las 49 industrias de French y se asigna la de mayor correlación, agrupada en 12 sectores al estilo FF12. Solo usa información pasada.

**Validación:**

| Medida | Resultado |
|---|---|
| Cobertura (acciones con ≥ 24 meses de historia) | 84 % de media: 71 % en el OOS 1977–2003 y 89 % en el holdout |
| Estabilidad mes a mes | 89 % mantiene su sector y 86 % su industria |
| R² *fuera de muestra* del retorno del mes siguiente sobre los dummies de sector | 2,3 % frente a 0,7 % de un placebo; con 49 industrias, 5,9 % frente a 2,9 % |
| Correlación del retorno de cada sector inferido con su homólogo de French | 0,78–0,92 en Manuf, BusEq, Shops, Other, NoDur, Chems, Enrgy, Hlth, Money y Durbl; **Telcm 0,62 y Utils 0,45** |
| Correlación mediana por industria (49) | 0,76 |
| Comprobación con k‑means sobre rangos de características que delatan el sector | Concordancia débil: NMI 0,08 frente a 0,02 del placebo |

El método distingue bien los sectores con retornos muy propios, pero clasifica peor utilities y telecomunicaciones: utilities sale con solo un 1–2 % de las acciones. Las características contables en rango, por sí solas, no identifican bien el sector. Por eso el método principal es el de retornos.

### Resultados

**1. ¿Cuánto del long-short es apuesta sectorial?** Se descompone LS = asignación sectorial (Σ (peso largo − peso corto) por sector × retorno medio del sector) + selección dentro del sector.

| Universo y periodo | LS bruto principal %/mes | Asignación sectorial (t) | Selección (t) | % varianza del LS por asignación | Inclinación sectorial media |
|---|---|---|---|---|---|
| Completo, 1977–2003 | 2,55 | 0,02 (0,2) | 2,53 (9,6) | 11 % | 0,33 |
| Completo, 2004–2016 | 1,17 | 0,07 (0,8) | 1,10 (2,2) | 4 % | 0,36 |
| Top 500, 1977–2003 | 1,58 | 0,07 (0,6) | 1,51 (8,1) | 32 % | 0,46 |
| Top 500, 2004–2016 | 0,12 | 0,07 (0,5) | 0,05 (0,2) | 18 % | 0,47 |

Las carteras **sí están inclinadas por sectores**: entre el 33 % y el 47 % del peso de cada pata está en sectores distintos de la otra. Pero esa apuesta **no genera rentabilidad** en ningún modelo ni periodo (t ≤ 1,4). **Toda la prima viene de elegir acciones dentro de cada sector.** Entre las grandes, la apuesta sectorial añade bastante ruido: el 32 % de la varianza.

**2. Carteras neutrales por sector** (deciles formados dentro de cada sector, sobre el mismo subconjunto de acciones con sector):

| Modelo | Versión | Completo 77‑03: Sharpe neto (α, t) | Completo 04‑16 | Top 500 77‑03 | Top 500 04‑16 |
|---|---|---|---|---|---|
| Principal (OLS compuestos) | Sin neutralizar | 1,63 (1,87; 8,8) | 0,62 (0,98; 3,2) | 0,95 (0,82; 3,2) | −0,11 |
| Principal (OLS compuestos) | **Neutral por sector** | **1,92** (2,05; 10,4) | 0,63 (0,89; 2,9) | **1,55** (1,08; 6,6) | −0,33 |
| LightGBM‑46 | Sin neutralizar | 2,51 (3,05; 13,4) | 0,92 (1,36; 3,8) | 1,15 (1,47; 6,2) | −0,17 |
| LightGBM‑46 | **Neutral por sector** | **2,64** (3,12; 13,8) | 0,97 (1,35; 3,9) | **1,77** (1,46; 7,5) | −0,45 |

- **Descubrimiento.** Neutralizar mantiene el IC (0,095 frente a 0,096), sube su t y **mejora el Sharpe**, sobre todo entre las grandes (top 500: de 0,95 a 1,55).
- **Holdout.** En el universo completo la mejora es pequeña (0,62 → 0,63; 0,92 → 0,97). En el top 500 empeora, aunque ahí no hay señal que proteger.

Es una mejora de cartera útil, pero se ha encontrado después del holdout, así que no cambia el modelo principal prerregistrado.

**3. Momentum industrial (Moskowitz y Grinblatt, 1999).** Se construye un factor INDMOM con las 49 industrias: formación de 6 meses, compra el 30 % superior y vende el 30 % inferior. Al añadirlo al spanning:
- Los modelos tienen una carga **negativa** sobre INDMOM (−0,3 a −0,4; t ≈ −4 en el descubrimiento). Su alfa apenas cambia (por ejemplo, el principal pasa de 1,87 a 1,78 %/mes, t = 8,7). El alfa no es momentum industrial disfrazado. La carga negativa refleja que los modelos están dominados por la reversión a corto plazo.
- **El cluster de momentum no carga en INDMOM** una vez está UMD (b ≈ 0). Tampoco lo hace SUV, que conserva su α (t = 5,5 y 3,1).

**4. Momentum de la acción frente al de su industria** (IC con el retorno del mes siguiente):

| Señal | Completo 77‑03 | Completo 04‑16 | Top 500 77‑03 | Top 500 04‑16 |
|---|---|---|---|---|
| Momentum de la acción, r12_2 | 0,053 (8,5) | 0,032 (3,0) | 0,041 (4,3) | 0,012 (0,9) |
| Momentum de su industria inferida | 0,022 (4,2) | 0,008 (1,1) | 0,031 (3,7) | 0,008 (0,6) |
| Momentum relativo al sector | 0,050 (9,1) | 0,029 (3,1) | 0,033 (4,5) | 0,012 (1,0) |

En el universo completo el momentum es **sobre todo específico de la empresa**: quitar el componente sectorial apenas reduce el IC. Entre las grandes, el componente industrial pesa más: el momentum de la industria tiene un IC de 0,031, frente a 0,041 el de la acción. Es coherente con Moskowitz y Grinblatt, cuya muestra está dominada por grandes empresas. Un sector mal asignado atenúa este contraste, así que el peso de la industria puede estar algo infravalorado.

**5. Características relativas a la industria (Asness, Porter y Stevens, 2000).** Se recalcula el rango de cada característica dentro de su sector y mes, y se compara su IC con el de la característica original.
- **Universo completo, descubrimiento:** solo mejora ST_REV, la reversión relativa al sector (IC 0,058 frente a 0,054, t de la mejora 3,7). **Empeoran 14**, entre ellas volatilidad, beta, momentum, D2P y emisión neta: su componente sectorial también predice. En el holdout mejoran PCM y LTurnover y empeoran 11.
- **Top 500:** mejora ST_REV y empeoran 8 en el descubrimiento; en el holdout no hay diferencias.

Al contrario que Asness et al., las versiones relativas al sector no mejoran en general. Puede deberse en parte al error de clasificación, que añade ruido a la versión relativa. La excepción robusta es la **reversión a corto plazo relativa al sector**.

**6. La estrategia aplicada dentro de cada sector** (`src/10_sector_strategies.py`, tablas `f10_estrategia_por_sector.csv`). Se usan las mismas predicciones, sin reentrenar. En cada sector inferido se calcula el IC dentro del sector y una cartera long-short por quintiles dentro del sector (10 pb); un sector cuenta en un mes si tiene al menos 20 acciones.

- **Universo completo, descubrimiento 1977–2003.** Funciona en los 12 sectores: IC 0,08–0,11 con el principal y 0,09–0,14 con LightGBM‑46, todos con t > 5. Mejores Sharpe netos del principal: Other 1,43, BusEq 1,42, Manuf 1,27 y Money 1,11. Los sectores pequeños (Chems, Telcm, Utils, Durbl) tienen el mismo IC pero un Sharpe de 0,3–0,5.
- **Universo completo, holdout 2004–2016.** El IC sigue siendo significativo en los 12 sectores (0,05–0,08). Tras costes, solo **tecnología (BusEq)** mantiene α claro (principal: Sharpe neto 0,56, α t 2,1; LightGBM‑46: 0,84, t 3,0). Manuf queda en el límite y el resto, entre 0,07 y 0,5.
- **Top 500, descubrimiento.** Funciona en todos los sectores evaluables salvo Chems (IC del principal 0,04 en BusEq a 0,08 en Money).
- **Top 500, holdout.** Desaparece en **todos** los sectores: ningún IC es significativo (el mayor t es 1,6, en Manuf) y el Sharpe neto es negativo en casi todos. No hay sector refugio entre las grandes.

**7. Modelos entrenados por sector** (`src/11_sector_training.py`, tablas `f11_*`). Para cada sector inferido se repite el walk-forward anual (10 años, purga de 1 mes, hiperparámetros congelados) usando solo las filas de ese sector en cada mes. Se compara con el modelo común sobre las mismas filas: IC dentro del sector y cartera neutral por sector (deciles, 10 pb).

| Universo y periodo | Modelo | IC común → por sector | ΔIC (t) | Sharpe neto común → por sector |
|---|---|---|---|---|
| Completo 77–03 | Principal (OLS compuestos) | 0,096 → 0,093 | −0,003 (−3,8) | 1,93 → 1,89 |
| Completo 77–03 | Ridge‑46 | 0,097 → 0,089 | −0,007 (−4,2) | 1,46 → 1,70 |
| Completo 77–03 | LightGBM‑46 | 0,108 → 0,093 | −0,015 (−10,9) | 2,64 → 1,40 |
| Completo 04–16 | Principal | 0,059 → 0,058 | −0,001 (−1,2) | 0,63 → 0,46 |
| Completo 04–16 | Ridge‑46 | 0,059 → 0,051 | −0,007 (−4,6) | 0,39 → 0,32 |
| Completo 04–16 | LightGBM‑46 | 0,072 → 0,060 | −0,011 (−7,5) | 0,97 → 0,42 |
| Top 500 77–03 | Principal | 0,061 → 0,056 | −0,005 (−2,9) | 1,53 → 1,33 |
| Top 500 77–03 | LightGBM‑46 | 0,069 → 0,057 | −0,012 (−2,7) | 1,73 → 1,31 |
| Top 500 04–16 | Principal | 0,009 → 0,006 | −0,004 (−1,0) | −0,32 → −0,46 |
| Top 500 04–16 | LightGBM‑46 | 0,008 → −0,005 | −0,013 (−2,0) | −0,41 → −0,60 |

- **Entrenar por sector empeora en todos los casos.** En el universo completo, de 72 combinaciones de sector × modelo × periodo, 36 empeoran con t < −2 y solo 1 mejora con t > 2 (Enrgy, principal, holdout).
- Tampoco ayuda en los sectores con contabilidad distinta: en financieras (Money) y utilities el ΔIC es negativo o nulo.
- **Cuanto más flexible el modelo, más pierde.** LightGBM pierde entre 0,011 y 0,015 de IC, porque cada sector tiene menos datos y los patrones se comparten entre sectores. La única excepción es el Sharpe del Ridge‑46 en el descubrimiento del universo completo (1,46 → 1,70), mientras su IC empeora.
- Los hiperparámetros son los del modelo común. Con menos filas el ridge encoge relativamente más y LightGBM (mínimo de 1.000 o 2.000 observaciones por hoja) apenas puede ramificar en los sectores pequeños; reajustarlos por sector sería otra prueba, con más riesgo de sobreajuste.

**8. Modelos por sector con hiperparámetros adaptados** (`src/12_sector_tuning.py`, tabla `f12_sector_hiperparametros.csv`). El punto 7 usaba los hiperparámetros del modelo común, que no son adecuados para muestras más pequeñas. Se prueban tres variantes. Toda elección se hace en la validación interna de los años de descubrimiento y se congela (valor modal) para el holdout:
- **A. Factor de escala compartido**, elegido en una rejilla de 5 valores: α_s = c·(n_s/n)·α_común en ridge y min_child_samples_s = c·(n_s/n)·valor común en LightGBM. El número de árboles se fija por *early stopping*. Es un único c por año para todos los sectores.
- **B. Rejilla completa por sector**: α ∈ {10⁻², …, 10⁵}; LightGBM con num_leaves {7, 31} × min_child_samples {50, 200, 1000}.
- **C. Encogimiento hacia el modelo común por Bayes empírico**, sin rejilla, para la OLS de compuestos y el ridge‑46. Cada año, λ_s = σ²_s/τ², con τ² (dispersión real de los coeficientes entre sectores) estimada por momentos.

En el universo completo LightGBM no se ha ejecutado con A y B: 16 configuraciones por sector con *early stopping* suponían más de 40 minutos por año (más de un día en total).

| Universo, periodo | Modelo | Común | Por sector, hiperp. comunes | A | B | C (Bayes empírico) |
|---|---|---|---|---|---|---|
| Completo 77–03 | Principal (OLS compuestos) | 0,096 | −0,003 (−3,8) | — | — | **−0,000 (−0,8)** |
| Completo 77–03 | Ridge‑46 | 0,097 | −0,007 (−4,1) | −0,007 (−4,2) | −0,007 (−5,2) | −0,004 (−2,2) |
| Completo 04–16 | Principal | 0,059 | −0,001 (−1,2) | — | — | **0,000 (0,1)** |
| Completo 04–16 | Ridge‑46 | 0,059 | −0,007 (−4,6) | −0,007 (−4,6) | −0,004 (−3,1) | −0,004 (−3,1) |
| Top 500 77–03 | Principal | 0,061 | −0,006 (−3,3) | — | — | **−0,001 (−0,5)** |
| Top 500 77–03 | Ridge‑46 | 0,057 | −0,007 (−2,2) | −0,005 (−1,3) | −0,007 (−1,8) | −0,003 (−0,9) |
| Top 500 77–03 | LightGBM‑46 | 0,070 | −0,012 (−2,9) | −0,019 (−5,5) | −0,013 (−3,7) | — |
| Top 500 04–16 | Principal | 0,008 | −0,003 (−0,7) | — | — | −0,001 (−1,5) |
| Top 500 04–16 | LightGBM‑46 | 0,007 | −0,012 (−1,9) | −0,003 (−0,5) | −0,007 (−1,2) | — |

La columna "Común" da el IC dentro del sector del modelo común; las demás, ΔIC frente a él (t).

- **Adaptar los hiperparámetros no rescata los modelos por sector.** A y B siguen por debajo del modelo común en todos los casos, a menudo de forma significativa. LightGBM es el que más pierde.
- **Bayes empírico es la mejor de las variantes por sector, pero no supera al modelo común.** En los compuestos estima casi ninguna dispersión real entre sectores (τ² ≈ 10⁻⁴) y vuelve prácticamente al modelo común: ΔIC ≈ 0. En el ridge‑46 la dispersión estimada es mayor y encoge menos. Esa dispersión probablemente está sobreestimada, porque la varianza de muestreo supone errores independientes dentro del mes. Aun así sigue algo por debajo del común.
- **Conclusión.** Los patrones que predicen el retorno son en gran parte comunes a todos los sectores: cuando el procedimiento puede elegir cuánto separar cada sector, decide no separarlos. Las variantes se han registrado como intentos (fase "post-holdout") y son análisis descriptivo.

**Conclusión sectorial.**
- Los modelos no ganan por apostar a sectores, sino por elegir acciones dentro de cada sector.
- Neutralizar por sector mejora el Sharpe del descubrimiento, sobre todo entre las grandes, sin perder IC.
- El momentum industrial no explica el alfa.
- La reversión funciona mejor medida respecto al sector.
- Entrenar un modelo por sector empeora frente al modelo común, también con hiperparámetros adaptados (rejilla compartida, rejilla por sector) o con encogimiento por Bayes empírico, que vuelve casi al modelo común: los patrones se comparten entre sectores.
- Ninguno de estos resultados cambia las conclusiones del holdout.

## 8 quater. Experimento Darwinex: 600 mayores, costes CFD y LambdaRank

`src/13_darwinex.py`, prerregistro en `data/processed/darwinex/preregistro.json` (fijado antes de calcular resultados), tablas `f13_darwinex.csv` y `f13_darwinex_vs_regresion.csv`. Piloto: `pilot/src/p11_darwinex.py`.

**Diseño.**
- Universo operable: cada mes, las 600 mayores por LME, como proxy de la lista de Darwinex. En el piloto, los miembros del S&P 500.
- Entrenamiento con el universo CPZ completo, walk-forward anual como en el resto del trabajo. Los hiperparámetros se eligen por el IC de la validación interna sobre las 600 mayores y se congelan en el holdout.
- Dos versiones de las características: rangos de todo el universo, o re-rankeadas dentro de las 600. La segunda es la única aplicable con datos solo del universo operable y en el piloto.
- Modelos:
  - OLS‑46.
  - LightGBM de regresión.
  - LightGBM `rank_xendcg`: consulta = mes, etiquetas = deciles del retorno, dos modelos simétricos (subida y bajada).
  - LightGBM `lambdarank` simétrico: ganancia lineal y truncación en 100 posiciones; con truncación completa era inviable en tiempo.
- Cartera long-short equiponderada con bandas: entra en el decil extremo y sale al dejar el quintil extremo.
- Costes:
  - Transacción de 5, 8 o 15 pb por unidad de turnover. La comisión implícita de 0,02 USD/acción con los precios reales del piloto es de 2,3 pb de mediana.
  - Financiación CFD de 0 %, 1,5 % o 3 % anual por pata. El escenario base es 8 pb + 1,5 %.

**Regla de decisión (prerregistrada):** se elige el modelo con mayor Sharpe neto base en el descubrimiento. Resulta ser **`rank_xendcg` con características re-rankeadas en las 600**.

| Modelo (rango 600) | Desc. 77–03: IC (t) | Desc.: Sharpe bruto / neto base | Holdout 04–16: IC (t) | Holdout: Sharpe bruto / neto base | Piloto 18–21: IC (t) | Piloto: Sharpe bruto / neto base |
|---|---|---|---|---|---|---|
| OLS‑46 | 0,060 (9,5) | 1,24 / 0,89 | 0,013 (1,4) | −0,02 / −0,37 | 0,024 (1,2) | 0,32 / 0,01 |
| LightGBM regresión | 0,064 (10,3) | 1,20 / 0,91 | 0,027 (3,0) | 0,48 / 0,14 | 0,019 (1,2) | 0,32 / −0,07 |
| **LightGBM `rank_xendcg`** | 0,067 (15,0) | **2,39 / 1,83** | 0,024 (3,6) | **0,78 / 0,14** | **0,034 (2,7)** | **1,42 / 0,56** |
| LightGBM `lambdarank` | 0,064 (11,2) | 1,43 / 1,07 | 0,018 (2,2) | 0,26 / −0,14 | 0,018 (1,0) | 0,03 / −0,39 |

**Lectura.**
- **El objetivo de ranking no mejora el IC** frente a la regresión. Con rango 600, ΔIC de xendcg = +0,002 (t 0,6) en el descubrimiento y −0,003 (t −0,5) en el holdout; lambdarank queda por debajo.
- **xendcg reduce a la mitad la volatilidad del long-short**, con un retorno medio similar. En el descubrimiento la volatilidad anual es 8,9 % frente a 16,7 %; en el holdout, 7,7 % frente a 13,3 %; en el piloto, 5,8 % frente a 12 %. Por eso su Sharpe bruto casi duplica al de la regresión en los tres periodos, aunque la diferencia de retorno medio no es significativa (t 0,5, −0,3 y 0,7). Es coherente con lo que se esperaba: el objetivo de ranking ordena mejor los extremos que forman la cartera.
- **Los costes deciden.** Con bandas, el turnover sigue siendo de 1,6–2,1 al mes. La financiación base del CFD (2 × 1,5 % anual) cuesta unos 0,25 %/mes, la mitad del retorno bruto del holdout (0,50 %/mes). En el holdout, el mejor modelo pasa de Sharpe 0,63 sin financiación a 0,14 en el escenario base y a −0,46 en el pesimista. Ningún α frente a FF5+UMD es significativo en el holdout ni en el piloto (t ≤ 1,0).
- **Re-rankear dentro de las 600 no pierde nada**, incluso mejora en el holdout. Basta con datos del universo operable.
- **LambdaRank no aporta.** Con truncación en 100 posiciones (sobre 2.000–2.700 acciones de entrenamiento) optimiza sobre todo la cola de las pequeñas. Además es entre 4 y 5 veces más caro de entrenar.
- **Cautelas.**
  - El holdout ya estaba consultado. El piloto (48 meses) es el único test casi ciego, y en él xendcg es el único modelo con IC significativo (t 2,7), con Sharpe neto base 0,56.
  - La deriva de los pesos entre meses se ignora en el turnover.
  - Las tasas de financiación de Darwinex no se han podido confirmar: se tratan como escenarios.

**Conclusión para Darwinex.** Con LightGBM `rank_xendcg` sobre las 600 mayores hay señal bruta modesta pero persistente. El escenario base deja un Sharpe neto de 0,1–0,6, sin α significativo. Que sea operable depende sobre todo de la financiación de los CFD y del turnover, no del modelo. Los siguientes pasos serían reducir el turnover (horizontes más largos, penalización explícita de costes) y confirmar las tasas de swap reales.

## 9. Limitaciones, incidencias y declaraciones

1. **Incidencia de alineación temporal (v1), corregida y declarada.**
   - *Qué pasó.* En una primera ejecución completa interpreté mal la prueba de timing de la fase 0 y etiqueté el retorno como del mes *t+1*, cuando es del mes *t*.
   - *Qué no afectó.* Las predicciones nunca usaron información futura: las características de cada fila son anteriores a su retorno.
   - *Qué sí afectó.* La alineación con factores externos: spanning, Ledoit‑Wolf y Sharpe comparados. También la fase 3: la variable de régimen se usaba con el retorno del mismo mes. Y desplazaba un mes los límites de los periodos.
   - *Cómo se detectó y corrigió.* Al comprobar la correlación con UMD por retardos. Se corrigió el origen, se añadió un **test automático de alineación con FF** a `07_tests.py` y se reejecutó todo el pipeline.
   - *Holdout consultado.* La versión 1 del holdout **ya se había consultado** y se declara como tal, según la guía. No se cambió ninguna decisión (clusters, especificación, regla del modelo principal ni hiperparámetros) a la vista de sus resultados; las reglas estaban fijadas en el código antes. Los resultados v1 están archivados en `archive/v1_desalineado_1mes/`.
2. **EBM sobre compuestos.** Se calculó en la v1 antes de fijar la regla de uso del EBM; se cuenta como intento ya realizado. En la v2 no se calcula porque la puerta no se cumple.
3. **Sin capitalización en niveles.** CPZ solo traen el rango de tamaño. La versión ponderada por capitalización se sustituye por la **mitad grande** (LME > mediana), y el control de tamaño de la fase 1 por la ordenación doble. Los resultados de la mitad grande del holdout indican que la prima reciente se concentra en las acciones pequeñas.
4. **Costes.** El coste de 10 pb por unidad de turnover es optimista para la mitad pequeña. El turnover mensual es alto, 2,0–2,9: comprar y vender casi toda la cartera cada mes, dominado por la reversión a 1 mes.
5. **Universo CPZ.** Solo incluye acciones con las 46 características completas, un universo más pequeño y "limpio" que CRSP completo. Los resultados no son directamente comparables con estudios sobre todo CRSP.
6. **Régimen.** La potencia es baja (pocos episodios de crisis) y no se han usado *vintages* de FRED‑MD, que en 2.A no son necesarias: todas las variables de régimen son financieras y no se revisan.
7. **PBO = 0.** Debe leerse con cautela, por lo dicho en la sección 5.6.

## 10. Reproducibilidad

`README.md` describe las fuentes, la descarga y el orden de ejecución (`src/00` → `src/08`).
- Las semillas son fijas (42).
- El registro de intentos está en `results/trial_registry.csv` (más `trial_returns.parquet`).
- Los tests de integridad, todos superados, están en `results/tables/f7_tests_integridad.csv`.
- La variante top 500 se ejecuta con `UNIVERSE=sp500` y escribe en `variants/sp500/`.
- Sectores: `python 09_sectors.py` (infiere los sectores, común a ambos universos) y `UNIVERSE=sp500 python 09_sectors.py`.
- Estrategia por sector: `python 10_sector_strategies.py` y `UNIVERSE=sp500 python 10_sector_strategies.py`.
- Modelos entrenados por sector: `python 11_sector_training.py` y `UNIVERSE=sp500 python 11_sector_training.py`.
- Hiperparámetros adaptados por sector: `UNIVERSE=sp500 python 12_sector_tuning.py` (completo) y `SKIP_LGBM=1 python 12_sector_tuning.py` (universo completo, solo variantes lineales).
- Experimento Darwinex (600 mayores, costes CFD, LambdaRank): `STAGE=disc python 13_darwinex.py`, después `STAGE=hold` y `STAGE=eval`; piloto: `python pilot/src/p11_darwinex.py`.
