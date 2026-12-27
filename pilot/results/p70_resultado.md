# p70 · LightGBM con optimizador en la lista de Darwinex, 2020-07..2026-11: NO PASA (25-12-2026)

Código congelado, una única ejecución. Confirmatoria número 30.

| Sharpe neto | Todo | 2020-07..2023-08 | 2023-09..2026-11 | Bruto | Costes x2 |
|---|---|---|---|---|---|
| **LightGBM + optimizador (decide)** | **0,46** | 1,43 | **-0,31** | 0,81 | 0,11 |
| Partes iguales + optimizador | 0,39 | 1,83 | -0,84 | 0,55 | 0,22 |
| LightGBM + regla | 0,47 | 1,20 | -0,01 | 0,87 | 0,07 |
| Partes iguales + regla | 0,40 | 1,14 | -0,22 | 0,58 | 0,23 |
| p32 (S&P 500, referencia) | 0,35 | | | | |

Filtro: 0,46 < 0,60; segunda mitad negativa; 0,11 < 0,30 con costes dobles. Tampoco llega a INDICIO.

- M4_OPT: 2,6 % neto anual, volatilidad 5,6 %, t 1,2, costes 1,9 % anual, 53 % de meses positivos, peor mes -4,4 %, caída máxima -10,3 %. DSR con 30 pruebas: 0,19. Con préstamo del 0,5 %: 0,42.
- Diferencias: LightGBM - partes iguales +0,07 (error 0,40) con optimizador; optimizador - regla -0,01 (error 0,25) con LightGBM y -0,02 (0,26) con partes iguales.
- Suma de rentabilidades netas por año de M4_OPT (%): 2020 4,3; 2021 9,4; 2022 7,1; 2023 -1,5; 2024 1,3; 2025 -3,4; 2026 -0,7.
- Sesgo de lista sin corregir: las cifras tienden a ser algo optimistas.

Decisión preregistrada: se cierra. Sin variantes de modelo, entradas, universo, costes o parámetros, y sin adoptar ninguna descriptiva.
