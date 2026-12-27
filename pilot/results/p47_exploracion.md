# p47 · Exploración: ¿dónde fallamos y cómo llegar a un Sharpe neto de 0,6?

23-12-2026. **Exploratorio, no confirmatorio:** unas 70 configuraciones sobre muestras ya usadas. Código en `src/p47_exploracion/`. Sharpe neto mensual, 2012-02..2026-11, S&P 500 (TODOS), salvo que se indique.

## Qué se ha probado
| Prueba | Resultado | Veredicto |
|---|---|---|
| Patas de p32 (sin costes, sobre la media del universo) | larga 0,13 %/año, corta 1,42 %/año; coste 0,35 % cada una. En CPZ 1967-2011 la corta también gana (t 2,2) | Hallazgo descriptivo |
| Corto en las 100 peores + largo en ETF | 0,50 con SPY, 0,41 con RSP; en LISTA 0,19 y −0,06 | No robusto |
| Lo mismo operando despacio | 0,91 al principio; era beta escondida por un error mío. Corregido: 0,53 / 0,41; LISTA 0,13 / −0,18 | No robusto |
| FRED-MD (113 series, 8 factores PCA, un mes de retraso) para mover los 13 temas, JKP 1985-2025 | igual peso 1,47; ridge 1,45; 5 regímenes 1,28 | No ayuda |
| FRED-MD para bolsa y bonos, 1985-2025 | fijo 0,78; ridge 0,78 (p placebo 0,08); regímenes 0,71 (p 0,38) | No ayuda |
| Modelos entrenados en CPZ (45 años) y aplicados a 2012-2026 | IC de 0,010 a 0,014 (t 2,1-2,5), pero neto 0,20-0,41 frente a 0,45 de R3 | Más señal, no más dinero |
| Compras de directivos (Form 4, 2008-2026) | sola −0,23 / −0,30; como tema 14: 0,49 frente a 0,46 | No ayuda |
| Temas a igual riesgo | 0,53 frente a 0,45; LISTA 0,33 frente a 0,30 | Mejora pequeña |
| Ejecutar 2-15 días más tarde | 0,38-0,46 | La señal es lenta: ejecución no crítica |
| Momentum de sectores con ETF | −0,14 | No |
| Giro de mes SPY | 0,37, igual que el azar (p 0,51) | No |
| Rebote RSI2 y TLT a fin de mes | 0,85 y 0,62; p 0,047 y 0,050 contra placebo; débiles en 2006-2011 | En el límite; solo observación |
| **Acciones + cesta pasiva SPY/IEF/GLD a igual riesgo** | **0,81 con p32; ver abajo** | **Única vía que llega** |

## Candidata: acciones + cesta (pesos por volatilidad pasada, bruto ≤ 100 %)
| Parte de acciones | Sola | Con cesta | Con cesta, en exceso de letras | LISTA, exceso |
|---|---|---|---|---|
| p32 | 0,29 | 0,81 | 0,64 | 0,57 |
| R1 | 0,23 | 0,72 | 0,56 | 0,46 |
| R2 | 0,47 | 0,87 | 0,72 | 0,67 |
| R3 | 0,46 | 0,99 | 0,82 | 0,65 |
| Media de las cuatro | 0,39 | 0,89 | 0,72 | 0,61 |

- Cesta sola: 0,82 (0,61 en exceso). Con p32 el total apenas la mejora en exceso (0,64); con la media, 0,72.
- p32 + cesta: IC90 del exceso [0,26; 1,02]; P(< 0,6) = 42 %; DSR 0,67 (N = 28) y 0,48 (N = 100). 2022-2026: 0,36.
- Otras cestas con la media de las cuatro: 0,77-1,02.
- Historia larga en exceso de letras (tipo p32 en CPZ + bolsa + bono, sin oro): 1967-81 0,84; 1982-99 1,44; 2000-11 0,67. Bono aproximado con GS10.
- Con supuestos prudentes (acciones 0,2, cesta 0,45, correlación entre 0 y −0,2): **0,46-0,51**.

## Fallos de proceso
1. Una sola fuente de rentabilidad durante 46 pasos.
2. Potencia: con error de 0,16-0,20, una mejora real de 0,15 solo pasa el filtro un 19-24 % de las veces. Descartamos mejoras pequeñas una a una en vez de promediarlas.
3. Mirar el Sharpe final y no de dónde sale (patas, costes, temas).
4. Información: solo precios y balances públicos, con señales publicadas.
5. Muestra 2012-2026 agotada: solo los datos nuevos (demo) pueden confirmar.
