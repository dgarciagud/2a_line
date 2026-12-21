# Réplica Muse1 (rama estudio-v3-v4). Parte 2, paso 1: revisión de la lógica

Fecha: 2026-12-15. Revisión hecha solo leyendo el código; todavía no se ha ejecutado nada. Los puntos marcados «por verificar» se comprobarán con los datos descargados de nuevo.

Archivos leídos:
- `study_2026-12-14/scripts/build_fundamentals.py`, `analysis.py` (las funciones que usa v3) y `download_edgar.py`;
- `study_v3_2026-12-15/scripts/v3.py` y `backtest_v3.py`;
- `study_v4_2026-12-15/scripts/factores_v4.py`, `cartera_v4.py` y `backtest_v4.py`;
- las salidas `controles.json`, `admision.csv`, `prior.json` y `pesos_bayes.csv`.

## 1. Información futura

| Punto | Dónde | Veredicto |
|---|---|---|
| Hechos EDGAR solo si `filed <= fecha − 1 día` | `build_fundamentals.snapshot`; `factores_v4.foto` y `_uno` (corte = d − 1) | Correcto |
| Fundamentales semanales | `merge_asof` hacia atrás sobre fotos de fin de mes natural. Una foto con fecha de sábado no se usa hasta esa fecha. | Correcto y conservador |
| Señales de precio | Usan cierres hasta la fecha de la señal. Beta y volatilidades: ventana móvil de 252 días. | Correcto |
| Ejecución | Al cierre siguiente (`pos = get_indexer + 1`). El retorno va de la ejecución k a la k+1. | Correcto |
| Pesos bayesianos v4 | Año y: solo retornos de factor conocidos a 31-12 de y−1. El índice es el día en que se conoce el retorno. | Correcto |
| Prior v4 | OSAP 1972-07 a 2011-12, todo anterior a la muestra | Correcto |
| Admisión v4 | Correlación con OSAP en 168 meses (2011-12 a 2024), que se solapan con el backtest | Sesgo leve: admite por fidelidad, no por rendimiento |
| Depuración de acciones (`prepara`) | Mira splits hasta `filed + 45 días` para detectar informes ya reexpresados. La tabla `PARTE_REAL` se construyó viendo las acciones posteriores a cada escisión. | Futuro leve, solo en la limpieza de datos |
| Prueba de datos truncados (v3 control 7; v4 «futuro») | Trunca hechos y precios, pero no la tabla de splits ni `PARTE_REAL` | Prueba válida pero incompleta |

## 2. Splits y precio real

- Yahoo `Close` con `auto_adjust=False` viene ajustado por splits pero no por dividendos. El precio realmente cotizado se reconstruye multiplicando por los splits posteriores. Es correcto, y es el mismo método que usé en la Parte 1.
- Las escisiones que Yahoo anota como «splits» se corrigen a mano con `PARTE_REAL` (12 casos). Las demás razones no enteras se tratan como split de factor 1.
- El BPA se reexpresa en base actual con todos los splits posteriores. Es coherente porque solo se usa en SUE (diferencias en la misma base).

## 3. Acciones en circulación y capitalización

- `mktcap = acciones a la fecha de corte (base real) × precio real del día`. Los splits entre el corte y la señal se aplican con `parte_real`. Es correcto.
- Control del repositorio: el 98,3 % de las capitalizaciones actuales está a menos del 10 % de Yahoo. Las 11 excepciones son BX 0,62, CHTR 0,66, CVNA 0,67, FOXA 0,76, KMB 0,54, SPG 0,86, JEF 0,88 y cuatro entre 1,10 y 1,12.
- **Empresas con varias clases de acciones o unidades (verificado con los datos descargados).** Mi hipótesis inicial era que se tomaba una sola clase en lugar de sumarlas, pero la causa es otra:
  - **FOXA:** companyfacts no trae la portada por clase. Solo tiene un dato de 2019 con valor 1, así que se usan las acciones diluidas.
  - **CHTR:** la portada cuenta solo la clase A, no las unidades de Advance/Newhouse.
  - **Efecto:** en estos casos la capitalización sale baja y BM, EY, CFY y S/P salen altos.
  - **Alcance:** 11 de 655 empresas están más de un 10 % lejos de Yahoo. Es un error menor y no cambia conclusiones agregadas.

## 4. Costes

- Comisión de 0,02 USD por acción con el precio real del día, más 6 pb, con tope de 40 pb, sobre |Δw| en cada lado. El tope solo actúa con precios por debajo de 0,6 USD, así que es irrelevante. Es correcto.
- **v3 carga una financiación del 1,5 % anual sobre bruto/2** (1,51 % al año, el doble que los costes de negociación). Esto no concuerda con lo que me confirmaste: Darwinex Zero no cobra swaps. Tampoco concuerda con v4, que usa financiación 0. Sin esa financiación, el Sharpe neto de v3 pasa de −0,19 a ≈ 0,00 (cálculo aproximado: (−1,48 + 1,51) / 7,99). La conclusión no cambia: sigue sin alfa. No es un error de código, sino un supuesto distinto entre v3 y v4. **No lo cambio en la réplica**, porque está en la especificación.
- v4 no carga coste de préstamo de títulos, salvo en la sensibilidad del 1 % (Sharpe 0,125). Supone que todas las acciones se pueden vender en corto (Darwinex: todas salvo OTIS).

## 5. Neutralidad

- v3 (`target_weights` + `neutraliza`): neutral por sector y beta en el 99,6 % de las semanas. La exposición máxima a un sector es 0,6 % y la beta residual es 0.
- Al reescalar después de recortar, un peso puede superar el tope del 2 % (máximo 2,02 %). Es irrelevante.
- `neutraliza` ajusta solo los valores que se negocian esa semana. Es una decisión de diseño, no un error.
- v4: neutral el 100 % de los meses (sector como máximo 0,18 %).

## 6. Diseño (no son errores de código)

- **Sesgo de supervivencia (el más grave).** El universo es la lista de Darwinex del 14-12-2026, aplicada desde 2011-2012. Faltan las empresas que quebraron, fueron compradas o dejaron de cotizar, y los sectores GICS son los de hoy.
  - En una cartera larga-corta el signo del sesgo no está claro. El lado corto pierde a los peores perdedores, lo que penaliza momentum, calidad y bajo riesgo. El lado largo de value pierde quiebras, lo que lo favorece.
  - Por eso «sin alfa» no es una conclusión totalmente robusta a este sesgo. Aun así, la réplica no puede corregirlo sin datos de bajas.
- **DSR.** Usa la dispersión de Sharpe de 22 pruebas anteriores, mezclando frecuencias semanales y mensuales. Es razonable.
- **Prior v4.** Residualiza con ^GSPC de precio, sin dividendos. Es menor.

## 7. Lo que hay que adaptar para ejecutar (sin tocar parámetros)

| Original | En la réplica |
|---|---|
| `/home/claude` (`contraste_osap.py`) | raíz de la copia |
| `/tmp/v/caps.csv` | `study_v3_2026-12-15/data/yahoo_marketcap_2026-12-15.csv` (copia que trae el repositorio) |
| `/tmp/osap/SignalDoc.csv` | caché OSAP de la réplica |
| `trials.jsonl` (los backtests añaden una línea y abortan si ya existe) | Archivo propio `replica_trials.jsonl` con las 22 pruebas anteriores. Así N (y el DSR) es el mismo, y el `trials.jsonl` original no se toca. |
| `congelado.sha256` (incluye hashes de `panel_weekly.parquet`, `scores.parquet` y `prior.json`) | Se comprueba solo el hash de los scripts. Los datos, al descargarse de nuevo, tendrán otro hash. |

Diferencias esperables por la descarga nueva:
- Yahoo recalcula los cierres ajustados;
- Yahoo puede haber cambiado algún símbolo;
- en EDGAR han podido entrar presentaciones nuevas, que no afectan al pasado porque se filtran por `filed`.

Si alguna diferencia de Sharpe supera 0,05, la explicaré con datos.
