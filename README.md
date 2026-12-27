# TFM · Línea 2.A — Descubrimiento de factores cross-seccionales con machine learning

Implementación completa del anexo práctico de la guía (línea 2, sublínea 2.A):
fases 0–5, registro de intentos, DSR, PBO y tests anti look-ahead.
La memoria de resultados está en `INFORME_2A.md`.

## Datos (todos gratuitos)

| Fuente | Qué se usa | Cómo se obtiene |
|---|---|---|
| Chen, Pelger y Zhu (2024), vía repositorio de S. Jansen (`data/equities/firm_characteristics`) | Panel acción × mes 1967–2016, 46 características en rango, retorno del mes de la fila (características conocidas al cierre del mes anterior), id anónimo de empresa (tensores NPZ) | Google Drive de los autores (`drive.usercontent.google.com`, ids en `download.py` del repo) |
| Ken French Data Library (`data/factors/ff_download.py`) | FF5 (2×3), UMD, ST_Rev, FF3 diario (volatilidad de mercado), 49 industrias | `mba.tuck.dartmouth.edu/.../ftp/*.zip` |
| AQR (`data/factors/aqr_download.py`) | QMJ, BAB, HML-Devil, UMD (EE. UU., mensual) | `www.aqr.com/-/media/AQR/Documents/Insights/Data-Sets/*.xlsx` |
| Jensen, Kelly y Pedersen (JKP, `jkpfactors.com`) | 13 temas y 153 factores, EE. UU., mensual, VW cap | `data.jkpfactors.com/public/[usa]_[all_themes]_[monthly]_[vw_cap].parquet` |
| Chen y Zimmermann (Open Source Asset Pricing) | Carteras long-short de 212 señales publicadas | paquete `openassetpricing` (Hugging Face, release 2025.10) |
| FRED | BAA y AAA (diferencial de crédito, variable de régimen) | `fred.stlouisfed.org/graph/fredgraph.csv?id=BAA,AAA` |

Los ficheros brutos se guardan en `data/raw/` y los procesados en `data/processed/`.

## Ejecución

```bash
cd src
python 00_build_panel.py     # Fase 0: panel, objetivo, pesos 1/N(t), factores externos
python hypotheses.py         # Hipótesis prerregistradas (signo y tema JKP de las 46)
python 01_screening.py       # Fase 1: cribado univariante
python 02_redundancy.py      # Fase 2: clusters, compuestos, clustered MDA
python 03_regime.py          # Fase 3: régimen (solo con hipótesis previa)
python 04_models.py          # Fase 4: FM, escalera, LOO por cluster, SHAP, carteras, DSR/PBO
python 05_holdout.py         # Fase 5: holdout 2004–2016 (una única ejecución)
python 05_holdout.py --bookkeeping  # Reregistra los intentos H_ y calcula los DSR del holdout sin reentrenar
python 06_compare.py         # Comparación con factores conocidos (IC, Sharpe, Ledoit-Wolf)
python 07_tests.py           # Tests de integridad y anti look-ahead
python 08_catalog.py         # Spanning por cluster y catálogo final de las 46 características
python 09_sectors.py         # Sectores inferidos (reenlace de ids + comovimiento con FF49) y análisis sectorial
python 10_sector_strategies.py  # Estrategia aplicada dentro de cada sector (IC y long-short por quintiles)
python 11_sector_training.py   # Entrenamiento separado por sector frente al modelo común
SKIP_LGBM=1 python 12_sector_tuning.py  # Modelos por sector con hiperparámetros adaptados (A escala, B rejilla, C Bayes empírico)
STAGE=disc python 13_darwinex.py; STAGE=hold python 13_darwinex.py; STAGE=eval python 13_darwinex.py  # Experimento Darwinex (600 mayores, costes CFD, LambdaRank)
```

`src/common.py` contiene utilidades (Newey-West, BH, DSR, PBO-CSCV, registro de intentos);
`src/wf.py` el motor walk-forward y los modelos (FM-Lewellen, OLS agrupada ponderada,
ridge, LightGBM, random forest, EBM).

## Decisiones de diseño relevantes

- **Alineación temporal verificada**: el `ret` de la fila *t* reaparece como `ST_REV`
  en *t+1* (ρ = 0,9999) ⇒ el `ret` de la fila *t* es el retorno **del mes t** y las
  características son las conocidas al cierre de *t−1*. Se confirma con los factores
  de French: el spread de r12_2 correlaciona 0,86 con UMD del mismo mes y ≈ 0 con los
  adyacentes (test automático en `07_tests.py`). `rdate = date`; los factores externos
  se alinean con ese mes. Una primera versión (v1) desplazó esta fecha un mes; está
  archivada en `archive/v1_desalineado_1mes/` y declarada en el informe.
- **Periodos por mes de retorno**: descubrimiento 1967-01…2003-12 (OOS del walk-forward 1977-01…2003-12); holdout 2004-01…2016-12.
- **Walk-forward**: anual, ventana de 10 años, purga de 1 mes; hiperparámetros elegidos
  solo con los 2 últimos años de cada ventana de entrenamiento. Primer año OOS: 1977.
- **Pesos 1/N(t)** en todos los ajustes; **N efectivo = meses** (t de Newey-West sobre
  series mensuales, retardo floor(4(T/100)^(2/9))).
- **Sin capitalización en niveles**: el conjunto CPZ solo trae el rango de tamaño (LME).
  La versión "ponderada por capitalización" se sustituye por la cartera restringida a la
  **mitad grande** (LME > mediana) y el control de tamaño de la fase 1 se hace con
  **ordenación doble** por terciles de LME (la guía admite una de las dos).
- **Turnover** con el identificador anónimo de empresa de los tensores NPZ; en los dos
  cambios de tensor (1986→1987 y 1991→1992) los identificadores cambian de espacio, lo que
  infla el turnover de dos meses (efecto despreciable y conservador).
- **Costes**: 10 pb por unidad de turnover (una cara).
- **Hipótesis prerregistradas** (`hypotheses.py`, `03_regime.py`) escritas antes de cada fase.
- **Regla de uso del EBM** (fijada por quien firma el TFM): el EBM solo se ajusta en
  un conjunto de variables si LightGBM mejora claramente a la OLS agrupada **y** al ridge
  (ΔIC con t NW ≥ 2 frente a ambos). Se evalúa por conjunto (`ebm_gate.json`): no se cumple
  en los compuestos y sí en las 46 características.

## Variante "S&P 500" (top 500 por capitalización)

```bash
cd src
export UNIVERSE=sp500   # TOP_N=500 por defecto
python hypotheses.py && python 01_screening.py && python 02_redundancy.py && python 03_regime.py
python 04_models.py && python 05_holdout.py && python 05_holdout.py --bookkeeping
python 06_compare.py && python 07_tests.py && python 08_catalog.py && python 09_sectors.py
```

Cada mes se toman las `TOP_N` acciones de mayor LME (rango de capitalización conocido al
formar la cartera). Las 46 características, el objetivo y los pesos se recalculan dentro del
subuniverso. Las salidas (panel, tablas, figuras, registro de intentos y logs) van a
`variants/sp500/`, sin tocar los resultados del universo completo. Las hipótesis de régimen
de la fase 3 se asignan al cluster que contiene su característica ancla (r12_2, ST_REV, Beta)
y solo se contrastan si ese cluster sobrevive al MDA. Informe: `variants/sp500/INFORME_SP500.md`.
- **Sectores inferidos** (`09_sectors.py`): el panel no trae SIC, así que el sector se infiere
  sin look-ahead. Primero se reenlazan los identificadores entre tensores (asignación húngara
  sobre características lentas y el retorno de diciembre, que reaparece en enero como ST_REV;
  precisión validada de ~99,9 %). Después, cada mes, se asigna la industria FF49 con la que
  más correlaciona el retorno en exceso del mercado de los 60 meses previos (mín. 24),
  agrupada en 12 sectores. Resultado: `data/processed/sectors.parquet`.

## Piloto S&P 500 2017–2021 con datos gratuitos (`pilot/`)

Reconstrucción de las 46 características para los miembros reales del S&P 500 con AlgoSeek (precios, repo ML4T) y SEC EDGAR (fundamentales point-in-time), y test ciego 2018–2021 de los modelos congelados de la variante sp500. Ver `pilot/INFORME_PILOTO.md`. La descarga de EDGAR necesita la variable `EDGAR_IDENTITY` (nombre y email de contacto exigidos por la SEC) en `pilot/.env`, que no se versiona.

El piloto sigue con los pasos p17–p36: datos 2022–2026, universo Darwinex, réplica y sesgo de supervivencia de la cartera v4 de Muse1 (WIKI Prices + SEC), diagnóstico de primas con JKP y OSAP (p31), cartera multitema a igual peso con costes (p32, p33), limpieza de momentum y reversión (p34), walk-forward de selección dentro de familia con PBO (p35) y holdout 2022–2026 con precios de Yahoo (p36: p32 y la regla R1 pasan su criterio preregistrado, sin diferencia fiable entre ellas). Cada paso tiene su preregistro y su resultado en `pilot/results/`. Las carteras de JKP usadas en p31 y p35 son de Jensen, Kelly y Pedersen (jkpfactors.com, licencia CC BY-NC 4.0).

Pasos p37–p44: selección de señales dentro de familia con OSAP (p37) y prueba de amplitud (p38); escalera de modelos de la 2.A con los 13 compuestos como entradas (p39) y la misma entrenada con la rentabilidad neutralizada por sector y beta (p42); ampliación con señales OSAP de precio y negociación (p40); diagnósticos de IC y Sharpe por fold (p41) y de importancia MDA (p43); y control de calidad de la capitalización (p44). Ni la selección, ni los modelos, ni la amplitud mejoran la cartera neta de p32, que sigue siendo la referencia: Sharpe neto 0,29 (t 1,44) en 2012–2026, sin alfa significativo frente a FF5 + momentum. Desde p44 se usa el dato corregido (`pilot/src/p32_referencia.py`, `pilot/results/p32_referencia.json`); p32–p43 conservan el original. Las señales y carteras de Open Source Asset Pricing son de Chen y Zimmermann (openassetpricing.com). p40 necesita además `pilot/src/p40_lanza_sec.sh`, que baja el historial de presentaciones de la SEC con la identidad de `pilot/.env`.

Pasos p45–p77: búsqueda de un Sharpe neto de 0,6 para una cuenta de acciones y ETF al contado de Darwinex Zero, sin apalancamiento. Ninguna versión cumple todos sus criterios en datos recientes.

| Pasos | Qué se prueba | Resultado |
|---|---|---|
| p45, p46 | Modelo de riesgo completo en p32; señales lentas y rápidas | No ayudan |
| p47, p48, p59, p62 | Exploración y estado del arte | Descriptivo |
| p49, p50 | Predecir la rentabilidad residual en CPZ y mezclarla con p32 | Pasa en CPZ; en 2012–2026, 0,26 frente a 0,29 |
| p51, p54, p57, p58 | Aprender pesos, velocidades, árboles y dos pasos en CPZ | No mejoran a los pesos aprendidos directamente |
| p52, p53 | Auditoría y reparación de los fundamentales | Mejores datos; p32 baja de 0,29 a 0,25 |
| p55, p56, p64 | Información nueva, noticias sobre beneficios, posiciones cortas (OSAP) | No pasan |
| p60, p61 | Fondos neutrales comparables con N-PORT | Diagnóstico |
| p65–p69 | Universo de Darwinex y 800 acciones más negociadas; escalera hasta LightGBM con optimizador | p69 pasa en CPZ: 1,17 neto en 2004–2011 |
| p70 | p69 en la lista de Darwinex, 2020-07..2026-11 | No pasa: 0,46 (1,43 y -0,31 por mitades) |
| p71, p72, p73 | Información más reciente y cuentas trimestrales | No pasan: 0,17 (p72) y 0,56 (p73) |
| p74 | Neutralidad sectorial | No pasa: 0,29 |
| p75 | Diagnóstico de la caída desde 2023-09 con SHAP | Reversión y tamaño; posible sesgo de la lista actual |
| p76 | Cesta de ETF a igual riesgo | No pasa: 0,54 en exceso de letras en 2012–2026, frente a 0,60 |
| p77 | Momentum residual (Blitz, Huij y Martens) en las 800 más negociadas, 1970–2026; descriptivo | Sharpe bruto de 1,2–1,3 por década hasta 1999, casi nulo en 2000–2020 y 0,47 desde julio de 2020 (0,30 neto), sin distinguirse de cero |

De p63 solo se publica la parte de OSAP: los datos de FINRA no se usan en ningún modelo. No se publican datos de terceros: precios, capitalizaciones, rentabilidades de fondos, letras del Tesoro ni series de Kenneth French. Los ficheros `*_sin_precios.csv`, `*_sin_letras.csv` y `p60_*_replica.csv` son versiones recortadas; las huellas de los preregistros corresponden a los originales. Los `*_lanza_*.sh` leen la identidad para la SEC de `pilot/.env`, que no se sube. `reproducir/` aún no cubre p37–p77. Señales por empresa de Open Source Asset Pricing (Chen y Zimmermann), CC BY 4.0; carteras de Jensen, Kelly y Pedersen, CC BY-NC 4.0.

## Réplica de Muse1 (`muse1_replica/`)

Informe de la réplica independiente de `dgarciagud/Muse1` (rama estudio-v3-v4, commit `11820ed`), la parte 1 (tendencia con ETF), la revisión del código, el parche de rutas aplicado y las salidas de referencia. El código de Muse1 no se copia: `reproducir/descarga_todo.sh muse1` lo clona en ese commit y aplica el parche.

## Reproducir los datos (`reproducir/`)

`reproducir/descarga_todo.sh` vuelve a bajar todos los datos (unos 12 GB) con las versiones fijadas que se usaron. Requisitos y detalles en `reproducir/README.md`.
