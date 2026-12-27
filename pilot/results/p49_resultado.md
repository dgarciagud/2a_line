# p49 · Predecir el retorno residual (CPZ): resultado

**PASA el filtro preregistrado**, con una reserva importante: casi toda la ventaja de 2001-2011 viene de 2001-2003.
Código congelado (huellas comprobadas al arrancar), una sola ejecución. Coste de 10 pb por dólar negociado, exposición bruta máxima de 1.

## Filtro
| Condición | Resultado | |
|---|---|---|
| M aporta a V0: alfa neta con t >= 2, 1987-2011 | 2,6 % anual, t 6,2 | sí |
| MEZCLA mejora a V0 en 2001-2011 | 0,80 frente a 0,41 | sí |
| MEZCLA: Sharpe neto >= 0,60 en 2001-2011 | 0,80 (intervalo del 90 %: 0,30 a 1,21) | sí |

## Sharpe neto
| Brazo | 1987-2011 | 1987-2000 | 2001-2011 |
|---|---|---|---|
| V0 (p32 en CPZ) | 0,66 | 0,89 | 0,41 |
| V0RES (señal de p32, carteras nuevas) | 1,13 | 1,24 | 0,98 |
| BRUTO (modelo sin residualizar) | 1,14 | 1,41 | 0,77 |
| **M (principal)** | 1,50 | 1,92 | 0,92 |
| **MEZCLA (28 % V0, 72 % M)** | 1,32 | 1,72 | 0,80 |
| M46 (descriptivo) | 1,77 | 2,59 | 0,85 |
| MSINREV (descriptivo) | 1,47 | 2,15 | 0,61 |

theta elegido en 1977-1986: 0,5 para V0RES, BRUTO y M; 1 para M46 y MSINREV.

## Análisis añadido después de ver el resultado (no preregistrado, no decide)
| Sharpe neto | V0 | V0RES | M | MEZCLA |
|---|---|---|---|---|
| 2001-2003 | 0,69 | 1,43 | 1,97 | 1,45 |
| 2004-2007 | -0,25 | 0,39 | 0,55 | 0,17 |
| 2008-2011 | 0,61 | 1,12 | 0,45 | 0,72 |
| **2004-2011** | 0,26 | 0,77 | 0,48 | **0,48** |

- Rentabilidad de MEZCLA en 2001-2011: 1,8 % anual con 2,3 % de volatilidad. Con el doble de coste, el Sharpe baja a 0,54 aproximadamente.
- V0RES obtiene en 2001-2011 un Sharpe parecido al de M sin aprender nada: la construcción explica buena parte de la mejora. Cambiar a V0RES ahora sería elegir después de ver el resultado.
- M frente a V0RES en 1987-2011: +0,37, p 0,06. M frente a BRUTO: +0,36, p 0,004.
- La reversión importa: sin ella, M baja de 0,92 a 0,61 en 2001-2011. Es la parte que puede estar inflada por usar el mismo cierre en la señal y la compra.

## Decisión según el preregistro
Preregistrar aparte (p50), sin cambiar nada, una única ejecución de MEZCLA en 2012-2026, y seguimiento en demo. Esa muestra ya se ha usado: un buen resultado allí no sería una confirmación limpia.
