# p69 · Escalera hasta LightGBM en las 800 más negociadas con optimizador: PASA (25-12-2026)

CPZ. Código congelado, una única ejecución. Costes de 10 pb (500 mayores) y 20 pb (resto). Peldaño final: **LightGBM** (regla con 1977-2003). Cumple las 5 condiciones.

| 800 empresas | IC 1977-2003 | t frente al aceptado | Sharpe neto 1987-2003 | 2004-2011 | Rotación mensual | Coste anual |
|---|---|---|---|---|---|---|
| M0 partes iguales | 0,042 | | 1,53 | 0,66 | 25 % | 1,0 % |
| M1 Fama-MacBeth | 0,049 | 1,1 | 1,38 | -0,07 | 60 % | 2,2 % |
| M2 OLS | 0,049 | 1,2 | 1,50 | 0,02 | 53 % | 2,0 % |
| M3 ridge | 0,048 | 0,9 | 1,46 | -0,06 | 51 % | 1,9 % |
| **M4 LightGBM** | 0,057 | **2,5** | **2,14** | **1,17** | 73 % | 2,9 % |

500 mayores: M0 1,01 / 0,51; M4 1,83 / 0,54.

Filtro: +0,96 sobre 500 con partes iguales (error 0,25); +0,66 en 2004-2011 (p 0,08, error 0,47); +0,97 sobre la regla (p 0,02); 1,17 >= 0,60; +0,51 sobre M0 en 2004-2011 (p 0,12, error 0,44). Mejora de IC en 2004-2011: +0,017, t 1,7.

## Revisión posterior (no preregistrada, no decide; src/p69_revision.py)
| Sharpe neto 2004-2011 | M4 | M4 sin reversión a un mes | M0 | M0 sin reversión |
|---|---|---|---|---|
| Costes del plan | 1,16 | 0,95 | 0,66 | 0,42 |
| Costes dobles | 0,67 | 0,55 | 0,39 | 0,24 |
| Costes triples | 0,17 | 0,15 | 0,11 | 0,07 |

- M4 por tramos: 2004-07 1,54; 2008-11 0,91. Sin sus 5 mejores meses, 0,87 en 2004-2011. Un año malo de 25 (2007, -1,0 %).
- Alfa frente a FF5 + momentum + reversión: 6,6 % anual en 2004-2011 (t 3,5).
- ST_REV es la característica más usada (20 % de la ganancia de los árboles en 2004-2011).
- Señal y compra al mismo cierre: no se puede retrasar un día con datos mensuales.

Decisión preregistrada: preregistro aparte y una sola ejecución con la lista de Darwinex desde julio de 2020. Sería la confirmatoria número 30. 2012-2026 no se ha usado aquí.

## Cuánto aporta cada paso (posterior, a petición; src/p69_descompone.py, results/p69_descomposicion.csv)
Sharpe neto, 800 empresas:

| | 1987-2011 | 1987-2003 | 2004-2011 |
|---|---|---|---|
| Partes iguales + regla | 0,96 | 1,29 | 0,20 |
| LightGBM + regla | 1,30 | 1,71 | 0,46 |
| Partes iguales + optimizador | 1,26 | 1,53 | 0,66 |
| LightGBM + optimizador | 1,82 | 2,14 | 1,17 |
| LightGBM + optimizador sin freno de costes | 1,78 | 2,08 | 1,14 |
| LightGBM + optimizador sin correlaciones | 1,44 | 1,89 | 0,45 |
| Partes iguales + optimizador sin freno de costes | 1,09 | 1,44 | 0,33 |
| Partes iguales + optimizador sin correlaciones | 1,15 | 1,45 | 0,43 |

2004-2011: LightGBM +0,26 con regla (error 0,42) y +0,51 con optimizador (0,44); optimizador +0,46 con partes iguales (0,22) y +0,70 con LightGBM (0,24).
