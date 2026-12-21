# p33 · Multitema con menos rotación: resultado

Archivos:
- Preregistro: `p33_preregistro.json`.
- Script: `src/p33_rotacion.py` (etapas `senales` y `backtest`).
- Cifras: `p33_resultado.json` y `p33_series_netas.csv`.
- Registro de la ejecución: `p33_log.txt`.

Control: V0 reproduce p32 exactamente (Sharpe neto 0,33).

## Decisión según el preregistro: SE MANTIENE P32

V1 mejora el Sharpe neto en +0,03 (0,33 → 0,36), con t emparejada de 0,58. Se pedían +0,10.

## Resultados (2012-2021, 119 meses, neto con 6 pb)

| Variante | Neto TODOS | Bruto TODOS | Rotación mensual | Coste anual | Dif. vs V0 (t) | 2012-17 | 2018-21 | Neto LISTA |
|---|---|---|---|---|---|---|---|---|
| V0 = p32 | 0,33 | 0,60 | 29 % | 0,74 % | — | 0,56 | 0,04 | 0,12 |
| **V1 suavizado + permanencia 200** | **0,36** | 0,47 | 13 % | 0,33 % | +0,03 (0,58) | 0,58 | 0,07 | 0,13 |
| V2 solo suavizado | 0,35 | 0,47 | 14 % | 0,36 % | +0,02 (0,41) | 0,55 | 0,08 | 0,13 |
| V3 solo permanencia 200 | 0,29 | 0,52 | 26 % | 0,65 % | −0,04 (−0,75) | 0,52 | −0,02 | 0,07 |
| V4 trimestral | 0,31 | 0,44 | 14 % | 0,37 % | −0,02 (−0,07) | 0,33 | 0,28 | 0,12 |
| V5 banda 0,50 pp | 0,22 | 0,39 | 17 % | 0,44 % | −0,11 (−1,19) | 0,45 | −0,06 | 0,20 |
| V6 sin reversión | 0,26 | 0,43 | 20 % | 0,51 % | −0,07 (−0,37) | 0,68 | −0,24 | −0,03 |

Sharpe deflactado de la mejor variante (V1, N = 7): 0,40. No es significativa.

## Lectura

1. **Reducir rotación funciona, pero lo que se ahorra en costes se pierde en prima.**
   - V1 baja la rotación del 29 % al 13 % y el coste del 0,74 % al 0,33 % anual.
   - Pero el Sharpe bruto cae de 0,60 a 0,47.
   - Las señales rápidas (reversión, estacionalidad, crecimiento de beneficios, bajo riesgo) aportan prima justo donde generan coste.
2. **El neto queda en torno a 0,3 con todas las técnicas** (0,22-0,36). Con estos datos parece el techo del multitema en grandes compañías.
3. **Quitar la reversión (V6) empeora**, sobre todo en 2018-2021 y en la lista de Darwinex. Su prima bruta compensaba su coste.
4. **En la lista de Darwinex nada pasa de 0,20.**
   - V5 llega a 0,20 y V0/V1 se quedan en 0,12-0,13.
   - Es el universo operable, y sigue siendo el punto débil.
5. **V4 (trimestral) es la única variante con 2018-2021 decente** (0,28 en todas las acciones y 0,38 en la lista). Pero pierde en 2012-2017. Mirada a posteriori es una de 7 variantes: no autoriza nada sin una prueba nueva.

## Avisos

- Misma muestra que p32; las diferencias entre variantes son pequeñas y ninguna es significativa.
- Los costes de 6 pb son conservadores frente a los 3 pb estimados para Darwinex Zero. Con 3 pb, V0 daba 0,41 en p32.
