# p53 · Reparación de fundamentales y efecto en p32

Corrección de datos. Reglas y criterios de aceptación fijados antes de medir (`p53_reglas.json`); p32 recalculada una sola vez, con sus reglas intactas. **Los datos mejoran con claridad y p32 no: 0,29 -> 0,25 neto.** Se adopta el dato reparado (`src/p32_referencia_v2.py`).

## Fallos encontrados
1. **Ventas parciales tomadas por totales.** Desde 2018 el código prefería los ingresos por contratos a los totales. Afecta al 25 % de las filas de financieras e inmobiliarias en 2022-26 (17 % en 2017-21) y al 2-3 % del resto. En 2024: AMT x15, CFG x9, UDR x217.
2. **Resultado operativo con una sola etiqueta.** Quien no la publica (muchas grandes industriales, petroleras y bancos) quedaba vacío. Sustituto: resultado antes de impuestos + intereses; acuerdo con el dato publicado 0,97.
3. **Beneficio bruto** sin alternativa cuando no hay coste de ventas. Sustituto por suma de partidas: acuerdo 0,85.

## Calidad (2012-2025)
| Característica | Cobertura | Parecido con JKP | Decisión |
|---|---|---|---|
| ebit_sale | 0,67 -> 0,92 | 0,22 -> 0,28 | aceptada |
| op_at | 0,75 -> 0,94 | 0,63 -> 0,76 | aceptada |
| gp_at | 0,56 -> 0,70 | 0,64 -> 0,72 | aceptada |
| at_turnover | 0,86 -> 0,97 | 0,72 -> 0,76 | aceptada |
| sale_me | 0,84 -> 0,96 | 0,78 -> 0,79 | aceptada |
| sale_gr1 | 0,92 -> 0,96 | 0,66 -> 0,69 | aceptada |
| saleq_su | 0,90 -> 0,97 | 0,39 -> 0,47 | aceptada |
| capx_gr | 0,81 -> 0,89 | 0,25 -> 0,25 | aceptada |
| ope_be | 0,71 -> 0,90 | 0,34 -> 0,26 | rechazada: baja el parecido |
| oaccruals_at | 0,68 -> 0,97 | 0,24 -> 0,54 | rechazada: acuerdo 0,52 < 0,80 |

oaccruals_at mejoraba mucho el parecido, pero no cumplía el criterio de acuerdo fijado antes: el sustituto mide los devengos por flujo de caja y no por balance. No se cambia la regla después de verlo.
ebit_sale sigue sin parecerse a JKP en 2022-25 (0,03). Causa no resuelta; el acuerdo de 0,97 descarta que sea el sustituto.

## Efecto en p32 (2012-02 a 2026-11)
| Sharpe neto | Total | 2012-16 | 2017-21 | 2022-26 |
|---|---|---|---|---|
| TODOS actual | 0,29 | 0,42 | 0,20 | 0,29 |
| TODOS reparado | 0,25 | 0,37 | 0,18 | 0,23 |
| LISTA actual | 0,22 | -0,04 | 0,24 | 0,42 |
| LISTA reparado | 0,21 | 0,08 | 0,18 | 0,35 |

Diferencia no significativa: t -0,7 y -0,1; correlación mensual 0,98; error de la diferencia de Sharpe 0,05.
Reproduce exactamente la referencia anterior con el dato antiguo.

## Límites
- p45-p50 usaron el dato sin reparar y no se han repetido. p50 aplicaba en nuestros datos modelos que usan varias de estas características; no está comprobado cuánto cambiaría.
- gp_at sigue vacío en financieras, por diseño de p32.
