# p61 · Otros fondos neutrales comparables: diagnóstico (25-12-2026)

Plan escrito antes de medir: `p61_config.json`. Descriptivo; no cambia p32 ni suma ensayos.

## Muestra y fuentes
- Fondos elegidos por nombre en el registro de la SEC 2011-2026, vivos y cerrados: 34 series neutrales y 13 largo-corto cuantitativos. 39 tienen informes N-PORT (484 informes).
- Rentabilidad mensual neta que declara cada fondo, menos letras. Control: la de VMNFX coincide con Yahoo (corr 0,9998).
- Folletos leídos: Vanguard, AQR, BlackRock, MDT, JPM, Fidelity, Steward, American Century, Franklin/QS, Invesco, Glenmede, Convergence. Comentario del gestor en informes anuales: BlackRock, AQR, MDT, AXS, Nuveen. En el de Franklin/QS no se extrajo el comentario ni la lista de señales. Del resto solo hay datos.
- Cambio sobre el plan: la rentabilidad no llega a 2019-07 en todos, y la atribución por posiciones solo se hace donde hay acciones directas en largo y en corto y al menos 45 meses desde 2021.

## Resultado
- Neutrales sin los ETF de reglas de AGF, incluidos cerrados, a igual peso: Sharpe -3,61 (2019-07/2020-12), 1,22 (2021/2026-09), 0,49 (todo).
- Fondo mediano: -1,42 hasta 2020 (1 de 11 en positivo) y 0,54 desde 2021 (5 de 11 superan 0,6; error de cada uno, cerca de ±0,45).
- De 22 fondos neutrales con datos (sin AGF; AXS/Cognios cuenta como uno), 10 dejan de informar entre 2019-12 y 2022-01: cierre, fusión o cambio de estrategia. Franklin/QS dio 1,76 desde 2021 y deja de informar en 2023.

| Desde 2021 | Sharpe neto | Tipo |
|---|---|---|
| Franklin/QS (hasta 2023-06) | 1,76 | modelo |
| Vanguard | 1,50 | modelo |
| BlackRock Global | 1,47 | modelo |
| AQR | 1,35 | modelo |
| Federated MDT (desde 2021-07) | 1,02 | modelo |
| AXS/Cognios | 0,54 | dos ratios, solo S&P 500 |
| Steward | 0,37 | modelo + analistas |
| JPM Research | 0,15 | analistas |
| Timothy | -0,03 | sin leer |
| Decathlon | -0,75 | sin leer |
| Fidelity (desde 2024-07) | -1,19 | analistas + modelo |

El mismo tipo de modelo (valor, calidad, momentum, por industria) también perdió y dejó de informar: American Century (-1,42 hasta 2020) e Invesco (-3,55 y -3,13).

## Acciones de nuestro panel frente al resto (desde 2021, bruto de costes, sin beta)
Ver `p61_atribucion.csv`. Sharpe dentro del panel: MDT 0,83, Steward 0,31, Glenmede 1,26, JPM 0,56, AXS 0,85, Convergence 1,16, Vanguard 1,30; mediana 0,85. Fuera: mediana 0,78. **p32 medido igual: 0,74** (neto y con beta, 0,40). Rentabilidad por 100 de bruto dentro: 1,4 a 6,6 %; p32, 1,9 %.

## Qué hay en las carteras
- Los 13 temas explican entre el 5 y el 20 % de los pesos de los fondos de modelo.
- Franklin/QS, Vanguard, AQR y MDT se inclinan a valor, beneficios, calidad, crecimiento del beneficio, momentum, inversión y emisión de deuda. Casi nada a riesgo bajo, estacionalidad, reversión, tamaño y devengos. p32 da el mismo peso a los 13.
- Señales que p32 no tiene: opinión de analistas y de directivos, texto de las conferencias, vínculos entre empresas e inversores informados (BlackRock); convicción de analistas y cambio del precio-beneficio (MDT); acciones muy vendidas en corto (Vanguard).
- AQR declara varios cientos de señales en cinco grupos: precio frente a valor, tendencias de precio y fundamentales, solidez, acciones de otros inversores y conducta de los directivos.
- Correlación entre Vanguard, BlackRock, AQR y MDT desde 2021: 0,18 a 0,46.

## Límites
- Cinco años y medio y un solo cambio de régimen; ninguna diferencia entre fondos es estadísticamente firme.
- El filtro por nombre puede dejar fuera fondos. AQR y BlackRock usan permutas: su cartera no se puede reconstruir.
- Elegir los siete temas mirando estas carteras es mirar 2019-2026: probarlos en 2012-2026 no valdría como prueba.
- p56 y p57 ya añadieron analistas y anuncios de resultados: sin mejora en 2004-2011 al aprender los pesos.
