# p77 · Momentum residual (Blitz, Huij y Martens, 2011) en las 800 más negociadas, hasta noviembre de 2026
Contraste descriptivo, con la receta fijada antes de ver resultados (p77_preregistro.json). Código: src/p77_momentum_residual.py, p77_informe.py, p77_controles.py, p77_grafico.py.

| Periodo | Empresas | Residual bruto | Residual neto | Normal bruto | Normal neto | Error del residual |
|---|---|---|---|---|---|---|
| 1970-1979 | 800 más negociadas | 1,23 | 0,96 | 0,68 | 0,55 | 0,34 |
| 1980-1989 | 800 | 1,27 | 0,96 | 0,90 | 0,72 | 0,31 |
| 1990-1999 | 800 | 1,30 | 1,05 | 0,91 | 0,76 | 0,33 |
| 2000-2009 | 800 | 0,07 | -0,11 | -0,17 | -0,24 | 0,33 |
| 2010-2016 | 800 | 0,01 | -0,31 | 0,35 | 0,22 | 0,36 |
| 2017-jun 2020 | S&P 500 | -0,18 | -0,35 | 0,36 | 0,29 | 0,49 |
| jul 2020-nov 2026 | Lista Darwinex | 0,47 | 0,30 | 0,02 | -0,06 | 0,35 |

**Lectura principal.** Antes de 2010: 0,82 bruto y 0,59 neto. Desde 2010: 0,17 y -0,04. Diferencia bruta -0,65 (error 0,30).

**Contraste externo (hasta 2025-12), Sharpe antes y después de 2010.** OSAP líquidas 0,79 y 0,17; OSAP ponderado por tamaño 0,66 y 0,08; JKP grandes 0,89 y 0,27; JKP mayores 0,84 y -0,10. Desde julio de 2020: 0,67, 0,31, 0,83 y 0,28. Correlación con la serie propia entre 0,51 y 0,84.

**Supervivencia.** S&P 500 desde julio de 2020: 0,42 bruto y 0,28 neto (falta el 4,4 % de los datos). Las bases académicas incluyen a las desaparecidas y también son positivas en ese tramo, así que el repunte no parece obra del sesgo.

**Comprobaciones.** Futuro alterado: diferencia 1e-15. Segundo cálculo: 4e-13. Puntuaciones barajadas, 400 repeticiones: Sharpe medio 0,003.

**Límites.** El texto del artículo no se pudo descargar: la receta sale de la ficha de Open Source Asset Pricing y de descripciones secundarias; que el residuo no incluya la constante es de memoria. El universo cambia dos veces (2017 y julio de 2020). En 1970-2009 cerca del 15 % de las 800 no tiene historia suficiente. Sin coste de alquilar acciones. Tramo reciente de 77 meses: un 0,47 con error 0,35 no se distingue de cero.
