# p73 · LightGBM + optimizador con señales contables trimestrales: NO PASA la etapa 1 (26-12-2026)

Código congelado, una única ejecución. CPZ, 800 más negociadas, neto de costes. M4 reproduce p69 (312 meses, dif. máx. 1e-16). La etapa 2 se ejecutó después como excepción pedida por el usuario; ver el final.

| Sharpe neto | 1987-2016 | 1987-2003 | 2004-2016 | 2004-2011 | 2012-2016 |
|---|---|---|---|---|---|
| M4: 26 características (p69) | 1,60 | 2,14 | 0,89 | 1,17 | 0,38 |
| **M4Q: 26 + 6 trimestrales** | **1,72** | 2,19 | **1,07** | 1,36 | 0,55 |
| ROT1 (control) | 1,54 | 2,12 | 0,76 | 1,03 | 0,24 |
| ROT2 (control) | 1,49 | 2,09 | 0,69 | 1,02 | 0,08 |

| Condición | Resultado | |
|---|---|---|
| Mejora >= 0,10 en 1987-2016 | +0,12 (error 0,15) | sí |
| p < 0,025 | 0,22 | **no** |
| Mejora >= 0,10 en 2004-2016 | +0,18 (error 0,25) | sí |
| Gana a los dos controles en 2004-2016 | +0,32 y +0,39 | sí |
| Neto >= 0,60 en 2004-2016 | 1,07 | sí |

- El acierto (IC) sube de 0,040 a 0,042; en 2004-2016, de 0,030 a 0,033.
- Las trimestrales reciben el 13 % de la importancia del modelo; las de los controles, el 5 %.
- Dirección favorable en todos los tramos, pero no se distingue del azar. No demuestra que no sirvan: con este error solo se detectaría una mejora de unos 0,30.
- M4 en 2012-2016 no se había medido: 0,38. El modelo ya perdía fuerza antes de 2020.

Decisión preregistrada: no hay etapa 2 y se cierran las cuentas trimestrales con LightGBM y optimizador.

## Etapa 2, por excepción: NO PASA (26-12-2026)
Lanzada a petición del usuario contra el plan, con la excepción escrita antes de ver nada (`p73_enmienda.json`). Mismo código congelado, una única ejecución. Prueba número 32. M4 reproduce p70 (77 meses, dif. máx. 1e-14).

| Sharpe neto, lista de Darwinex | Todo | 2020-07..2023-08 | 2023-09..2026-11 | Costes x2 |
|---|---|---|---|---|
| M4 (p70) | 0,46 | 1,43 | -0,31 | 0,11 |
| **M4Q** | **0,56** | 2,14 | **-0,52** | 0,22 |

- No cumple: 0,56 < 0,60; segunda mitad negativa; 0,22 < 0,30 con costes dobles. Sí mejora a M4: +0,10 (error 0,21, p 0,35).
- Suma anual (%): 2020 5,5; 2021 10,9; 2022 12,0; 2023 -1,4; 2024 2,1; 2025 -6,2; 2026 -3,9.
- IC 0,015 (M4: 0,021); desde 2023-09, 0,001 (M4: 0,008). Bruto desde 2023-09: -0,21.
- DSR con 32 pruebas: 0,26. Lista de hoy, con sesgo a favor.

Queda cerrada la vía de acciones de EE. UU. con LightGBM, optimizador y señales trimestrales.
