# p55 · ¿Hay información nueva que ayude? (búsqueda, 24-12-2026)

Descriptivo: carteras públicas de OSAP (octubre de 2026), brutas, deciles ponderados por capitalización, todas las señales de cada tipo. No es una prueba de estrategia. Código: `src/p55_informacion/`.

| Tipo de dato | Señales | 2004-2016 | 2017-2024 | Problema |
|---|---|---|---|---|
| Opciones | 9 | 1,48 | 0,75 (casi todas acaban en 01-2023) | Reflejan sobre todo el coste de préstamo; al corregir OptionMetrics sus datos en 2024, su rendimiento cayó con fuerza (OSAP, issue 156) |
| Precio | 43 | 0,62 | 0,49 | Ya las usamos; mucha rotación |
| Analistas | 11 | 0,48 | 0,43 | De pago (IBES); con el filtro de tamaño medio-grande, 0,19 |
| Balances | 91 | 0,56 | 0,19 | Ya las usamos |
| Negociación (incluye posiciones cortas) | 12 | 0,33 | -0,36 | Sin prima reciente |
| 13F | 4 | sin dato | sin dato | Solo funcionan en empresas menores; DelBreadth sola: 0,28 |

- Muravyev, Pearson y Pollet (JF 2025): 162 anomalías, 0,14 % al mes antes del préstamo y -0,01 % después; nada si se quitan las acciones caras de prestar. En JFE 2025: las señales de opciones predicen porque reflejan ese coste. Solo leídos resúmenes.
- Deriva tras resultados: Martineau (2022) la da por desaparecida desde 2006 fuera de las microempresas (visto en un resumen).
- FINRA (posiciones cortas): host no permitido en este entorno; no se ha comprobado desde cuándo hay ficheros gratuitos.
- Novedad útil: OSAP publica ya por empresa 209 señales hasta 12-2025 en Hugging Face (CC BY 4.0), incluidas analistas y posiciones cortas.

## Juntar tipos (bruto, igual riesgo por tipo)
| | 2004-2016 | 2012-2022 | 2017-2025 |
|---|---|---|---|
| Balances + precio (lo que usamos) | 0,91 | 0,78 | 0,36 |
| + analistas | 0,88 | 0,69 | 0,40 |
| + analistas y negociación | 0,82 | 0,54 | 0,20 |
| + opciones, datos antiguos | 1,36 | 1,20 | sin dato |
| + opciones sin CPVolSpread, SmileSlope, dCPVolSpread ni skew1 | 0,99 | 0,76 | sin dato |

Las opciones sin esas cuatro señales, solas: 0,02 en 2017-2022 (frente a 0,66 con todas).

## Pista: noticias sobre beneficios (vista a posteriori)
| Bruto, deciles VW | 2004-11 | 2012-16 | 2017-20 | 2021-25 | 2012-25 |
|---|---|---|---|---|---|
| AnnouncementReturn (reacción del precio a los resultados) | 0,81 | 0,59 | 0,92 | 0,62 | 0,69, puesto 6 de 169 |
| AnalystRevision (cambio mensual de la previsión de BPA) | 0,40 | 0,20 | 1,53 | 0,60 | 0,74, puesto 4 de 169 |
| REV6 (revisiones de 6 meses) | 0,62 | 0,10 | 0,07 | 0,87 | 0,44, puesto 29 |

Con el otro filtro (todas las empresas por encima del percentil 20 de la NYSE): 0,45, 0,39 y 0,63.
Correlación con lo que ya usamos: 0,02 y 0,16. Estar entre las mejores de 169 infla el dato: es una hipótesis, no una prueba.
AnnouncementReturn ya se construyó en p40, pero diluida entre las señales de precio; nunca se midió un tema propio.
