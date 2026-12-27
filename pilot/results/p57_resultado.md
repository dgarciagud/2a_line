# p57 · Pesos aprendidos con 26 características + 9 noticias: NO PASA (24-12-2026)

Pedido por el usuario tras p56. CPZ + OSAP, 500 mayores, neto de 10 pb, código congelado, una única ejecución. Cumple 2 de 4 condiciones.

| Sharpe neto | 1987-2011 | 1987-2003 | 2004-2011 |
|---|---|---|---|
| Lineal, 26 entradas (p51) | 1,05 | 1,31 | 0,38 |
| **Lineal, 35 entradas (principal)** | **1,30** | 1,67 | **0,38** |
| Árboles, 26 (p54) | 1,17 | 1,43 | 0,50 |
| Árboles, 35 (descriptiva) | 1,42 | 1,83 | 0,43 |

| Condición (LINEAL) | Resultado | |
|---|---|---|
| Mejora >= 0,10 en 1987-2011 | +0,25 (error 0,08) | sí |
| p < 0,025 | 0,003 | sí |
| Mejora > 0 en 2004-2011 | -0,004 (error 0,16) | no |
| Sharpe neto >= 0,60 en 2004-2011 | 0,38 | no |

- Aprender los pesos sí aprovecha las noticias mejor que el reparto igual (+0,25 frente a +0,07 en p56), pero toda la mejora es anterior a 2004.
- Las noticias reciben el 24 % del peso absoluto en 1987, 31 % en 2004 y 29 % en 2011. El algoritmo sigue dándoles peso cuando ya no aportan, porque aprende de toda la historia.
- REV6 recibe peso negativo (-0,06), contra su signo publicado, y AnalystRevision positivo: el modelo usa la revisión del último mes y descuenta la acumulada.
- Parte de la mejora de 1987-2003 puede venir de que las señales se publicaron por funcionar en esos años.

Decisión: se cierra el aprendizaje de pesos con noticias en CPZ. 2012-2026 no se ha usado (siguen 29 pruebas confirmatorias).
