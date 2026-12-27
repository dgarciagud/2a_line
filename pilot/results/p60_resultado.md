# p60: qué hacen los fondos neutrales que no hace p32 (diagnóstico, 25-12-2026)

Plan escrito antes de medir: `p60_config.json`. Código: `src/p60_*.py`. No es una prueba de estrategia y no cambia p32. Todo bruto de costes salvo la rentabilidad del fondo.

## Datos
- Vanguard Market Neutral (VMNFX): 29 informes N-PORT (2019-09 a 2026-09), unas 500 posiciones, 194 % de bruto. La réplica con posiciones públicas tiene correlación 0,94 con el fondo y se desvía 0,2 % anual.
- AQR (QMNIX): entre 2019-09 y 2024-03 usa swaps sin detalle; solo hay detalle útil desde 2024-06. La réplica con acciones de EE. UU. tiene correlación 0,26: no sirve para concluir.
- BlackRock (BDMIX): sin N-PORT localizado por ticker. Fuera.

## Resultado, VMNFX, 2019-10 a 2026-09 (84 meses; error del Sharpe 0,38)
| Parte | Bruto | % anual por 100 de bruto | Sharpe |
|---|---|---|---|
| Todo | 1,93 | 3,29 | 0,92 |
| Dentro de nuestro panel (S&P 500) | 0,36 | 5,49 | 1,05 |
| Fuera | 1,56 | 2,78 | 0,69 |
| Lista Darwinex | 0,56 | 4,86 | 0,93 |
| p32 TODOS (neto) | 1 | 1,07 | 0,31 |

Dentro del panel, por unidad de bruto: entre sectores 1,83; dentro del sector, parte explicada por los 13 temas 0,42 (Sharpe 0,14, IC90 [-0,52; 0,75]); resto 2,39 (Sharpe 0,80, IC90 [0,39; 1,28]).

- Señales: exposición positiva a crecimiento del beneficio, rentabilidad, emisión de deuda, valor, calidad y momentum; casi nula a inversión y estacionalidad; negativa a riesgo bajo, reversión y tamaño pequeño.
- R2 ajustado de los pesos: 13 temas 0,10; 42 características 0,14; con 33 señales más, 0,15. Ver `src/p60_techo.py` para el máximo razonable.
- Sobre las mismas acciones, correlación trimestral con la rentabilidad: fondo 0,056 (t 2,1); composite de p32 0,008 (t 0,3).
- Rotación trimestral de una dirección 0,31. El 75 % de las posiciones conserva el signo a un trimestre y el 37 % a un año.
- Copia tras la publicación (unos 60 días): Sharpe 0,92 en todo; 0,99 dentro del panel.

## Avisos
- El fondo se eligió sabiendo que le fue bien. Antes de este periodo (2010-01 a 2019-09) su Sharpe neto fue 0,19; de 2017 a 2019-09, -1,24. Con todo, 0,55 desde 2010, con una caída máxima del 28 %.
- Se han mirado varios cortes de los mismos 84 meses. Nada de esto confirma una estrategia.

## Lo que dice el propio fondo (folleto 2026-04-28 e informes anuales 2008-2026, SEC)
Leído después del análisis de posiciones; debió leerse antes.
- Folleto: solo describe el objetivo (neutral a beta, valoración razonable y crecimiento frente a su sector). No publica fórmulas ni pesos. Comisión 0,20 %; dividendos de los cortos 1,75 %; coste neto de préstamo 0,00 %; rotación anual 108 %.
- Modelo hasta el informe de 2020: cinco temas (valoración, crecimiento, calidad, decisiones de la dirección, sentimiento), comparados con el sector; sectores casi neutrales porque "las apuestas sectoriales no añaden valor".
- Informe de 2021: aparece un sexto tema, "defensivo": acciones con muchos cortos.
- Febrero de 2023: red neuronal propia aplicada a los seis temas, mezclada con las puntuaciones tradicionales; clasificación diaria.
- Hasta 2010 una parte la gestionaba AXA Rosenberg.
- Decisiones de la dirección: emitir acciones, endeudarse e inversión. Sentimiento: comportamiento del precio y noticias.
