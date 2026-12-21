# Réplica independiente de Muse1 (rama estudio-v3-v4, commit 11820ed)

Fecha: 2026-12-15.

Lo que se ha respetado:
- No se ha hecho ningún push.
- El repositorio clonado y la copia `parte2/original` siguen sin cambios: `git status` está limpio y `diff -r` no da diferencias.
- `trials.jsonl` sigue con sus 22 líneas. Los dos backtests de la réplica se anotaron en `parte2/replica/study_2026-12-14/replica_trials.jsonl`, que parte de las mismas 20 pruebas previas, así que el DSR se calcula igual.
- No se ha cambiado ningún parámetro.

## 1. Resultados

Convenciones:
- Sharpe con tipo libre de riesgo 0, como en el repositorio. La Parte 1 da también el Sharpe sobre letras (^IRX).
- Rendimiento y volatilidad anualizados con la media aritmética. CAGR entre paréntesis.
- Caída máxima sobre el patrimonio neto. Costes: negociación al año, y financiación aparte.

| Estrategia | Fuente | Rendimiento (CAGR) | Volatilidad | Sharpe neto | Caída máx. | Costes/año |
|---|---|---|---|---|---|---|
| Tendencia ETFs | réplica | 0,13 % (−0,10 %) | 6,83 % | 0,02 (−0,23 sobre ^IRX) | −34,7 % | 0,52 % |
| Tendencia ETFs | repositorio | — | — | — | — | — |
| Referencia comprada | réplica | 7,18 % (6,94 %) | 9,69 % | 0,74 (0,56 sobre ^IRX) | −28,5 % | 0,05 % |
| **v3** semanal | réplica | −1,80 % (−2,10 %) | 7,98 % | **−0,226** | −46,1 % | 0,73 % + fin. 1,51 % |
| **v3** semanal | repositorio | −1,48 % (−1,78 %) | 7,99 % | **−0,185** | −43,4 % | 0,72 % + fin. 1,51 % |
| v3 | diferencia | −0,32 pp | −0,01 pp | **−0,041** | −2,7 pp | +0,01 pp |
| **v4** bayesiana mensual | réplica | 0,99 % (0,91 %) | 4,17 % | **0,238** | −15,5 % | 0,83 % |
| **v4** bayesiana mensual | repositorio | 1,02 % (0,94 %) | 4,17 % | **0,245** | −15,2 % | 0,83 % |
| v4 | diferencia | −0,03 pp | +0,01 pp | **−0,007** | −0,3 pp | 0,00 pp |

Otras cifras (réplica frente a repositorio):

- **v3:**
  - Sharpe bruto: 0,054 frente a 0,094;
  - DSR: 0,006 frente a 0,009;
  - beta con el SPY: −0,098 frente a −0,097;
  - rotación semanal: 6,7 % frente a 6,6 %;
  - Sharpe por tramos: 2012-15 −0,86 frente a −0,75; 2016-26 −0,09 frente a −0,06.
- **v4:**
  - Sharpe bruto: 0,437 frente a 0,444;
  - alfa: 1,40 % (t 1,31) frente a 1,43 % (t 1,34);
  - DSR: 0,246 frente a 0,257;
  - Sharpe con un 1 % de coste de préstamo: 0,118 frente a 0,125.
  - Los 180 meses netos correlacionan al 0,9996 con `backtest_v4.csv` del repositorio, con una diferencia máxima de 0,23 pp en un mes.

**Parte 1. El repositorio no contiene ningún estudio de tendencia con ETFs.** La rama solo trae `resultado_v3.json` y `resultado_v4.json`, así que no hay cifra con la que comparar. Lo que comprobé en la Parte 1 fue el método:
- precios reales con splits (EEM ×3, SLV ×10, XLE 2:1 en 2025);
- una señal recalculada a mano;
- fechas de entrada de cada ETF.

El código y los resultados de la Parte 1 se congelaron con sha256 antes de abrir el código de Muse1.

**Añadido después.** El resultado original no está en GitHub, pero sí en el documento «Especificación de tendencia con ETFs» (Claude Docs, 15-12-2026):

| | Réplica | Documento | Diferencia |
|---|---|---|---|
| Tendencia: retorno neto anual | 0,13 % | 0,1 % | ≈ 0 |
| Tendencia: retorno antes de costes | 0,65 % | 0,6 % | ≈ 0 |
| Tendencia: costes | 0,52 % | 0,5 % | ≈ 0 |
| Tendencia: volatilidad | 6,83 % | 6,3 % | +0,5 pp |
| Tendencia: Sharpe neto | 0,019 | 0,02 | ≈ 0 |
| Tendencia: Sharpe bruto | 0,096 | (no publicado) | — |
| Tendencia: caída máxima | −34,7 % | −33 % | −1,7 pp |
| Pasiva: retorno anual | 7,18 % | 7,2 % | ≈ 0 |
| Pasiva: volatilidad | 9,69 % | 10,2 % | −0,5 pp |
| Pasiva: Sharpe | 0,74 | 0,71 | +0,03 |
| Pasiva: caída máxima | −28,5 % | −25 % | −3,5 pp |

Ninguna diferencia de Sharpe supera 0,05. Las diferencias de volatilidad y caída máxima pueden deberse a medir con datos diarios en lugar de mensuales, pero no lo he comprobado porque no tengo el código original de la Parte 1.

Controles internos de la réplica:

| Control | Repositorio | Réplica |
|---|---|---|
| Diferencia de score con datos truncados, v3 | ≈ 1e-15 | ≈ 1e-15 |
| Diferencia de score con datos truncados, v4 | ≈ 1e-15 | ≈ 1e-15 |
| Factores admitidos en v4 | 17 | 17, los mismos |
| Prior v4 | — | idéntico byte a byte (mismo sha256) |
| Pesos bayesianos por año | — | iguales a 4 decimales |
| Pruebas de señal al azar | t bruto pequeño | t bruto pequeño |
| Pruebas de futuro conocido | ≈ 100 % de períodos positivos | ≈ 100 % de períodos positivos |
| Capitalizaciones de v3 a menos del 10 % de Yahoo | 98,3 % | 98,3 % |

## 2. Diferencias de Sharpe superiores a 0,05

**Ninguna.** La mayor es la de v3, −0,041.

La explicación más probable son pequeñas diferencias de datos entre las dos descargas de Yahoo y EDGAR: cierres ajustados recalculados y presentaciones nuevas. Lo que apunta en esa dirección:
- el panel semanal ya no tiene el mismo hash;
- el peso máximo es del 2,98 % una semana (2015-11-02), frente al 2,02 %;
- la diferencia se reparte entre años (2013 −1,6 pp, 2024 −1,9 pp y el resto menos de 1 pp), en vez de concentrarse en una fecha.

No he podido comparar semana a semana, porque el repositorio no guarda la serie de v3. La diferencia de v4 (−0,007) es ruido.

## 3. Errores encontrados, por gravedad

1. **Grave (diseño): sesgo de supervivencia.** El universo es la lista de Darwinex de diciembre de 2026, aplicada desde 2011, con sectores GICS de hoy. Faltan las empresas que quebraron o fueron compradas. En una cartera larga-corta el signo del sesgo es ambiguo: puede ocultar algo de rendimiento en los cortos de momentum, calidad y bajo riesgo. La réplica no puede corregirlo sin datos de bajas.
2. **Medio (supuesto): v3 carga un 1,5 % de financiación sobre bruto/2** (1,51 % al año). Darwinex Zero no cobra swaps, y v4 usa financiación cero. Sin ella, el Sharpe neto de v3 sería ≈ 0,00 en el repositorio y ≈ −0,04 en la réplica. No es un error de código, pero hace que v3 y v4 no sean comparables en costes.
3. **Bajo: empresas con varias clases de acciones o unidades.** Afecta a FOXA, CHTR, BX y KMB, entre otras.
   - **Causa:** companyfacts no da la portada por clase, o solo cuenta la clase A.
   - **Efecto:** la capitalización sale baja y los ratios de valor, altos.
   - **Alcance:** 11 de 655 empresas.
4. **Bajo: información futura en la limpieza de datos.**
   - `prepara` mira splits hasta 45 días después de cada presentación.
   - `PARTE_REAL` se construyó viendo las acciones posteriores a cada escisión.
   - La prueba de datos truncados no trunca la tabla de splits.
   - Impacto esperado: nulo o mínimo.
5. **Bajo: admisión de factores en v4.** La correlación con OSAP se mide en 2011-2024, que se solapa con el backtest. Admite por fidelidad de la definición, no por rendimiento.
6. **Bajo: costes de v4.** No carga préstamo de títulos (con un 1 %, el Sharpe baja a 0,12) y supone que todo se puede vender en corto.
7. **Trivial.**
   - Prior: ^GSPC sin dividendos.
   - El tope del 2 % se supera ligeramente tras reescalar en v3.
   - DSR: mezcla pruebas semanales y mensuales en la dispersión de Sharpe.

No he encontrado errores de código que cambien resultados: la información futura, los splits, el precio real, el coste por acción, la ejecución al cierre siguiente y la neutralidad son correctos.

## 4. ¿Cambia la conclusión de que ninguna estrategia demuestra alfa?

**No.**
- **v3:** Sharpe −0,23 en la réplica y −0,19 en el repositorio. Sin financiación quedaría en torno a 0.
- **v4:** Sharpe 0,24. El intervalo del 95 % va aproximadamente de −0,26 a 0,75, la t del alfa es 1,3 y el DSR 0,25.
- **Tendencia con ETFs:** Sharpe 0,02 (−0,23 sobre letras), frente a 0,74 de la referencia siempre comprada.

La única salvedad es el sesgo de supervivencia (error 1). Como su signo es ambiguo, la afirmación exacta es «no se demuestra alfa con estos datos», no «no hay alfa».

## Archivos

- `parte1/`: código propio, datos, resultados y `congelado_parte1.sha256`.
- `parte2/revision_logica.md`: revisión del código antes de ejecutarlo.
- `parte2/replica/`: copia ejecutada. `parte2/herramientas/cambios_rutas.diff` recoge los únicos cambios: rutas, registro de pruebas y comprobación de hashes.
- `parte2/herramientas/*.log`: salida de cada etapa.

## 5. Contraste con las especificaciones publicadas (Claude Docs, 15-12-2026)

Las especificaciones de v3 y de la cartera bayesiana (v4) coinciden con el código ejecutado y con los resultados replicados. Lo que añaden a esta réplica:

- **v3.**
  - La propia especificación ya corrigió después del resultado el supuesto de financiación (mi error 2). La cuenta es de acciones y ETFs al contado, sin apalancamiento. Sin financiación el Sharpe queda en 0,00, y el bruto del 200 % no se puede ejecutar en esa cuenta.
  - Los cambios de beneficio/precio y apalancamiento se decidieron después de ver el contraste con OSAP, por eso v3 cuenta como prueba nueva.
  - El problema de varias clases de acciones (mi error 3) ya se conocía: IBKR, VIRT y RRR se excluyen.
  - La exclusión de los splits en la prueba de información futura está justificada en el documento.
- **v4.**
  - El mínimo de factores admitidos se bajó de 20 a 17 después de ver la admisión, antes de mirar rentabilidades. Está documentado, pero es un cambio a posteriori.
  - La frecuencia mensual no fue del todo ciega, porque la v2 había ido mejor mensual que semanal.
  - El prior anticipaba un Sharpe teórico de 0,9-1,0 antes de costes. El resultado bruto fue 0,44 y el neto 0,24, coherente con la pérdida de eficacia tras la publicación.
  - El coste de préstamo de títulos del 0 % estaba pendiente de confirmar en MT5.
- **Tendencia con ETFs.** Usa un margen del 100 %, visto en MT5 para TLT, y no hay swap en la ficha.

Nada de esto cambia la conclusión: ninguna de las tres estrategias demuestra alfa.
