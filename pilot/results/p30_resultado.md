# p30 · Sesgo de supervivencia de la v4 y de B en 2012-2017 (WIKI Prices): resultado

Preregistro: `p30_preregistro.json` (20-12-2026, antes de calcular). Scripts:
- `src/p30_enlace.py`: enlace ticker → CIK;
- `src/p30_sec.py` y `src/p30_lanza_sec.sh`: descargas de la SEC;
- `src/p30_supervivencia.py`: panel, backtests y resultados.

Datos: `p30_resultado.json`, `p30_series_mensuales.csv`, `p30_enlaces.csv`, `p30_log.txt`.

## Datos y cobertura

- **Universo:** miembros del S&P 500 en cada fecha de señal, de 2012-01 a 2017-12 (72 meses, unos 501 por fecha).
  - 617 de las 641 tickers tienen precio en WIKI.
  - El panel con características tiene unos 485 valores por fecha.
- **Enlace ticker → CIK:** 641 de 641. 520 salen de mapeos conocidos validados y 108 del prefijo XBRL de los FSDS de la SEC; hay 7 cadenas de emisor sucesor (Google → Alphabet, Mylan, Medtronic…) y 13 asignaciones manuales validadas.
  - La revisión encontró tickers reutilizadas mal enlazadas en el mapeo actual: CPWR, DNB, BBT, EP e IR.
  - DNB ya estaba mal en los enlaces de AlgoSeek (enero a abril de 2017), pero p24 y p28 empiezan en 2018 y no se ven afectados.
- **Brazos:**
  - TODOS: todos los miembros.
  - LISTA_DARWINEX: los que tienen algún CIK de su cadena en la lista Darwinex de hoy (372 de 641 tickers).

## Resultado principal (2012-2017, neto)

| | TODOS | LISTA_DARWINEX | Diferencia (lista − todos) | t NW(6) de la diferencia | Correlación |
|---|---|---|---|---|---|
| v4 | **0,84** (t 2,49) | 0,53 (t 1,56) | −0,31 | −1,47 | 0,83 |
| B | **−0,06** (t −0,12) | 0,14 (t 0,38) | +0,21 | 0,53 | 0,65 |

Más datos de la v4:
- volatilidad del 2,5 % anual;
- rentabilidad del 2,1 % anual en TODOS y del 1,2 % en la lista;
- coste del 0,4 % anual;
- unos 471 valores activos en TODOS y 307 en la lista.

## Decisión según el preregistro

- **v4: sigue como candidata.** TODOS tiene Sharpe 0,84 (mínimo 0,1) y la diferencia es −0,31 (máximo 0,3). En esta muestra la lista de supervivientes rinde algo menos que el universo completo: no hay sesgo de supervivencia a favor.
- **B: sigue descartada.** El Sharpe de TODOS es −0,06, frente al mínimo de 0,5.

## Sensibilidades

| | v4 TODOS | v4 lista | v4 dif. | B TODOS | B lista | B dif. |
|---|---|---|---|---|---|---|
| Base | 0,84 | 0,53 | −0,31 | −0,06 | 0,14 | +0,21 |
| Sin 2012-2013 | 0,39 | 0,19 | −0,20 | −0,20 | 0,24 | +0,45 |
| Deslistado −30 % (6 marcadas) | 0,84 | 0,53 | −0,31 | −0,06 | 0,14 | +0,21 |
| Sin los 15 meses-acción con discrepancia > 20 puntos | 0,84 | 0,52 | −0,32 | −0,08 | 0,13 | +0,20 |

El deslistado al −30 % no cambia nada: ninguna de las 6 marcadas (ADT, ESV, NBR, SE, TGNA, WIN) estaba en cartera al desaparecer. Buena parte del Sharpe de la v4 en TODOS viene de 2012-2013, que son justo los años con peor cobertura de deslistadas en WIKI.

## Secundaria 2012-2021 (WIKI + AlgoSeek; 2018-2021 ya se conocía)

| | TODOS | LISTA_DARWINEX | Diferencia | t | Meses |
|---|---|---|---|---|---|
| v4 | −0,01 | −0,18 | −0,18 | −1,13 | 118 |
| B | −0,29 | 0,10 | +0,39 | 1,49 | 119 |

**Esto es lo más importante para la cuenta.** En el S&P 500, sin sesgo de supervivencia, la v4 (14 factores) gana en 2012-2017 y pierde en 2018-2021. En los 10 años completos su Sharpe es prácticamente cero.

## Control de fuente

El solape de 2017 con AlgoSeek no es factible: AlgoSeek empieza en enero de 2017 y las características necesitan 12 meses de historia. Se sustituye por una comparación de la v4 del brazo lista en WIKI con la v4 replicada (precios de Yahoo, universo Darwinex completo) en los mismos 72 meses:
- correlación mensual de 0,67;
- Sharpe de la réplica en esos meses de 0,42.

Las diferencias se deben al universo (solo S&P 500 aquí) y a la fuente de precios.

## Exploratorio (método p28b, bruto, cubierto de beta; no decide nada)

| Grupo | TODOS | LISTA_DARWINEX |
|---|---|---|
| Software (ingreso diferido + emisión) | 0,32 | −0,12 |
| Salud por SIC (capital de I+D; farmacéuticas y equipos juntos) | 0,73 | 0,47 |

El capital de I+D en salud aguanta en la muestra sin supervivencia (0,73 bruto, 71 meses). Es un resultado elegido a posteriori, en bruto y con una sola señal: si se quisiera seguir, haría falta un preregistro propio.

## Desviaciones e incidencias (documentadas, sin cambiar parámetros)

1. El solape de 2017 con AlgoSeek se sustituyó por el control con la réplica (ver arriba).
2. En el exploratorio, los grupos SIC de p28 no separan farmacéuticas de equipos sanitarios: se usa el grupo de salud completo.
3. WIKI tiene filas sueltas en festivos (de 1 a 9 tickers); se usan solo los días de cotización del SPY.
4. Se corrigieron tres fallos de cálculo durante la ejecución (filas de festivos, nombre de columna "T", beta duplicada). Ninguno afecta a parámetros ni umbrales.
5. 24 tickers miembros no tienen precio en WIKI y quedan fuera de ambos brazos.

## Límites

- No es una prueba fuera de muestra: la v4 y B se diseñaron con datos que se solapan con 2012-2019.
- Solo cubre el S&P 500; la lista Darwinex real incluye valores fuera del índice.
- Los grupos son por SIC, no por GICS.
- WIKI no trae la rentabilidad del día de deslistado, y en 2012-2013 solo cubre la mitad de las deslistadas.
- La potencia es baja: con 72 meses, el error típico de la diferencia de Sharpe ronda 0,2.
