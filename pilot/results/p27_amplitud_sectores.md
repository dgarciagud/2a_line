# p27 · Amplitud de los sectores de Darwinex Zero

19-12-2026. Script: src/p27_amplitud_sectores.py. Es descriptivo: no se mide el rendimiento de ninguna estrategia.
Datos:
- 666 acciones de la lista Darwinex con su sector y grupo GICS;
- precios diarios de 2023-12 a 2026-11 (réplica v4);
- cobertura de EDGAR.

## 1. Amplitud por sector

La **amplitud efectiva** es el número de apuestas independientes. Se calcula como el ratio de participación de los autovalores de la correlación de los residuos, una vez quitados el mercado y la media del sector. Es lo que puede explotar una cartera neutral por sector.

| Sector | Valores | Apuestas efectivas | Correlación media (residuo de mercado) | Dispersión mensual | Coste 0,02 $/acción (pb) | Cobertura contable | IR teórico (IC 0,02) |
|---|---|---|---|---|---|---|---|
| Salud | 90 | 42 | 0,14 | 10,2 % | 1,2 | 92 % | 0,45 |
| Consumo discrecional | 88 | 41 | 0,19 | 8,7 % | 2,4 | 86 % | 0,44 |
| Industriales | 119 | 36 (54 si se separa por grupos) | 0,16 | 7,4 % | 1,2 | 91 % | 0,42 |
| Consumo básico | 40 | 25 | 0,24 | 6,9 % | 2,2 | 91 % | 0,35 |
| Finanzas | 102 | 23 | 0,27 (bancos 0,67) | 5,9 % | 1,7 | 62 % | 0,33 |
| Materiales | 40 | 18 | 0,21 | 7,5 % | 2,6 | 93 % | 0,29 |
| Tecnología | 106 | 18 (58 si se separa por grupos) | 0,08 | 10,0 % | 1,1 | 95 % | 0,29 |
| Comunicación | 25 | 16 | 0,12 | 10,3 % | 3,1 | 88 % | 0,28 |
| Utilities | 28 | 15 | 0,52 | 4,2 % | 2,7 | 71 % | 0,27 |
| Energía | 19 | 9 | 0,51 | 6,1 % | 2,8 | 83 % | 0,21 |
| Inmobiliario | 8 | 4 | 0,36 | 5,2 % | 1,3 | 68 % | 0,15 |
| **Suma neutral por sector** | 665 | **≈ 247** | | | | | **0,77** |
| Suma neutral por grupo industrial (25 grupos) | 665 | **≈ 365** | | | | | **0,94** |
| Sin neutralizar sectores | 665 | 68 | 0,08 | | | | 0,57 |

Lectura:

1. **La neutralidad aumenta la amplitud.** Quitar el componente sectorial multiplica las apuestas independientes por unas 4 (de 68 a 247). Bajar al nivel de grupo industrial añade otro 50 % (365).
   - Tecnología es el caso claro. La correlación media es baja (0,08), pero semiconductores y software se mueven en sentido contrario. Separados en grupos pasan de 18 a 58 apuestas.
   - Industriales pasa de 36 a 54.
   - Parte de esa ganancia es mecánica (los grupos pequeños tienen menos grados de libertad), así que es una hipótesis que hay que contrastar, no un hecho.
2. **Sectores con amplitud de verdad:**
   - Salud, Consumo discrecional, Industriales y Tecnología (por grupos) suman unas 195 apuestas, alrededor del 55 % del total.
   - Tienen alta dispersión (7–10 % al mes), costes bajos (1–2,4 pb) y cobertura contable del 86–95 %.
3. **Sectores pobres para elegir valores dentro de ellos:**
   - Utilities, Energía, Inmobiliario y Bancos tienen correlaciones internas de 0,5 a 0,7 y poca dispersión (3–6 %). Los mueve un factor común: tipos de interés o materias primas.
   - Darwinex solo tiene 8 inmobiliarias.
4. **Finanzas:** los factores genéricos de la v4 no aplican.
   - GP tiene una cobertura del 0 %, Accruals del 17 % y ChNWC del 23 %.
   - En cambio, el 100 % de los bancos publica depósitos, margen de intereses y provisiones, y el 86 % de las aseguradoras publica primas y siniestros.
   - Hoy la v4 trata a los bancos con datos incompletos.

## 2. Datos sectoriales gratuitos disponibles (EDGAR XBRL, % de empresas con datos desde 2015)

| Indicador | Software | Semis | Bienes de capital | Salud | Consumo discr. | Bancos | Seguros |
|---|---|---|---|---|---|---|---|
| Cartera de pedidos pendiente (RPO, desde 2018) | 93 % | 60 % | 64 % | 37 % | 22 % | — | — |
| Ingreso diferido | 100 % | 80 % | 91 % | 76 % | 73 % | — | — |
| Inventario | — | 100 % | 92 % | 89 % | 81 % | — | — |
| I+D | 86 % | 100 % | 73 % | 76 % | 27 % | — | — |
| Pagos en acciones | 100 % | 100 % | 99 % | 100 % | 100 % | 95 % | 86 % |
| Depósitos, margen de intereses, provisiones | — | — | — | — | — | 100 % | — |
| Primas y siniestros | — | — | — | — | — | — | 86 % |

## 3. Qué hacen los fondos cuantitativos grandes y cómo se traslada con datos gratuitos

| Práctica profesional | Versión con datos gratuitos |
|---|---|
| Comparar cada valor solo con sus pares directos (subindustria) y un modelo de riesgo fino | Ordenación y neutralidad por grupo industrial GICS (25 grupos) en lugar de por sector |
| Indicadores propios de cada industria ("fundamental quant") | Señales sectoriales a partir de XBRL: cartera de pedidos, ingreso diferido, inventario frente a ventas, intensidad de I+D, dilución por pagos en acciones, y depósitos, margen y provisiones en bancos |
| Un modelo común con matices por sector, contraído hacia el modelo global (no modelos sueltos por sector) | Bayes jerárquico: el peso de una señal en un sector = peso global + desviación sectorial contraída hacia cero según su ruido |
| Asignar riesgo donde hay amplitud | Presupuesto de riesgo por sector proporcional a √(apuestas efectivas), fijado de antemano |
| Fechas exactas de publicación y datos tal como se conocían | Ya lo tenemos: `filed` de EDGAR y la hora del 8-K |
| Costes dentro de la optimización | Banda de no-operación y rebalanceo mensual. p26 mostró que la rotación semanal no compensa |
| Protocolo de investigación estricto | Preregistro, pocas pruebas, una sola mirada a la validación y la cuenta real como prueba final |

## 4. Problemas estadísticos antes de probar nada

- **Pruebas múltiples:** 11 sectores × varias señales dan decenas de pruebas, con 20 a 120 valores por sector, y las ganancias por sector son muy ruidosas. Ya vimos en p14/p15 que el IC por sector no se sostiene. La alternativa profesional es evaluar **una sola cartera compuesta** con todas las señales sectoriales, no cada sector por separado.
- **Historia corta de algunos datos:** la RPO solo existe desde 2018 (ASC 606), así que con ella la muestra de diseño es mínima.
- **Muestra reutilizada:** los factores genéricos ya se han mirado en 2012–2026. Las señales sectoriales nuevas no, pero conozco el mercado de esos años. La validación honesta sigue siendo la cuenta real desde 2027.
- **Supervivencia:** la lista Darwinex son empresas que siguen cotizando. p26 mostró que eso puede inflar algunas señales, así que habría que repetir el contraste con AlgoSeek 2017–2021.

## 5. Propuesta p28 (pendiente de aprobación)

1. **Prueba A · neutralidad más fina:** la v4 igual, pero neutral por grupo industrial en vez de por sector. Es una prueba.
2. **Prueba B · señales sectoriales:** un compuesto con una o dos señales por grupo, fijadas de la literatura antes de mirar:
   - Software: crecimiento del ingreso diferido y dilución por pagos en acciones (signo negativo).
   - Semis y hardware: inventario frente a ventas (signo negativo).
   - Bienes de capital: cartera de pedidos frente a ventas (desde 2018) y acumulaciones.
   - Salud: capital de I+D frente a valor de mercado (Chan, Lakonishok y Sougiannis 2001).
   - Consumo discrecional: crecimiento del inventario frente al de las ventas.
   - Bancos: crecimiento de depósitos y provisiones (signo negativo).

   Se combinan con pesos jerárquicos contraídos hacia el global. Es una prueba.
3. **Prueba C:** B combinada con la v4, con pesos de riesgo fijados de antemano. Es una prueba.

Criterio, igual que en p26: Sharpe neto de 2020–2026 de al menos 0,6 y t de al menos 2 para B, o que C mejore a la v4 en al menos 0,2 de Sharpe. Se contrasta la supervivencia con AlgoSeek.
