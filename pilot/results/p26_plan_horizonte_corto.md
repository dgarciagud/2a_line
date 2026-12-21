# p26 · Investigación de un componente de horizonte corto (plan, antes de ver resultados)

16-12-2026. Objetivo: comprobar si hay un componente con un Sharpe neto claramente mayor que el de la v4 (~0,25) y poco correlacionado con ella, operable en Darwinex Zero. La meta orientativa es un Sharpe de 1 combinado (ver p25_diseno_cuenta.md).

## Por qué horizonte corto y por qué estas dos señales

Grinold-Kahn: IR ≈ IC × √(apuestas independientes al año) × eficiencia de transferencia. Una cartera mensual de 500 valores con factores lentos hace pocas apuestas independientes: los factores están correlacionados y se repiten de un mes a otro. Hay dos maneras habituales de ganar amplitud con datos que tenemos.

1. **S1 · Deriva tras resultados (EAR).** Ordenar las empresas por su retorno anormal en los 3 días alrededor del anuncio de resultados. Comprar las de mejor reacción y vender las de peor, y mantenerlas unos 60 días de mercado (Chan, Jegadeesh y Lakonishok 1996; Brandt et al. 2008).
   - Cada día entran anuncios nuevos, así que las apuestas se renuevan durante todo el año.
   - Dato: la hora exacta del 8-K con item 2.02 en EDGAR. Lo tienen 707 de 708 empresas, con unos 2.600 anuncios al año de 2010 a 2026. Si el anuncio se acepta después de las 16:00 de Nueva York, el día 0 es la sesión siguiente.
2. **S2 · Reversión corta residual.** Retorno de la última semana limpio de mercado, sector y factores de la v4. Comprar los perdedores y vender los ganadores, con rebalanceo semanal (Da, Liu y Schaumburg 2014).
   - La reversión bruta en grandes empresas está muy castigada por costes y por el rebote entre compra y venta. Solo se acepta si sobrevive a la ejecución retrasada y a los costes.

No añado más señales: cada una cuenta como prueba.

## Problemas estadísticos conocidos y cómo se tratan

| Problema | Tratamiento |
|---|---|
| Rebote entre compra y venta: la reversión con cierres se infla | Señal con el cierre de t y ejecución con la apertura de t+1 y con el cierre de t+1. Se informan las dos, y decide la del cierre de t+1. |
| Costes: un horizonte semanal multiplica la rotación | Coste por lado de 0,02 $/precio + 6 pb (como la v4), con sensibilidad a 10 pb. Solo se opera si el cambio de peso supera una banda fija. Decide el Sharpe neto. |
| Supervivencia: los precios HF solo tienen empresas vivas, y la reversión compra perdedores, que desaparecen más | Contraste con AlgoSeek 2017-2021, que incluye a las que salieron del índice, como en p24. Si la diferencia es mayor de 0,3 de Sharpe, se descarta. |
| Precios HF sin dividendos | En horizontes de 1 a 60 días el efecto es pequeño. Se anota. |
| Pruebas múltiples | 2 señales × 2 ejecuciones + 1 combinación = 5 pruebas, más las ya hechas en el proyecto. DSR con todo el recuento. |
| Muestra reutilizada | Diseño en 2012-2019. Una sola mirada a 2020-2026 sin tocar parámetros. La cuenta real desde 2027 es la validación definitiva. Ninguna de estas señales se ha medido aún en el proyecto, pero conozco la historia del mercado en esos años. |
| Coincidencia con la v4 | Correlación mensual con la v4 y Sharpe de la combinación con pesos fijados de antemano (inversos a la volatilidad, 50/50 en riesgo). |

## Reglas fijas (no se ajustan con los resultados)

- Universo: miembros del S&P 500 del día que están en la lista de Darwinex de Muse1. Así se usan los mismos 667 valores operables.
- S1:
  - EAR = retorno del valor menos el del SPY en los días −1, 0 y +1;
  - entrada en el cierre del día +2;
  - mantenimiento de 60 sesiones;
  - cada día, ordenación por EAR frente a los anuncios de los 90 días anteriores;
  - largo en el 30 % superior y corto en el 30 % inferior, con igual peso;
  - neutral en beta con el SPY dentro de la cuenta (en Darwinex el SPY se opera al contado).
- S2:
  - señal el viernes;
  - residuo de la regresión transversal del retorno de 5 días sobre sector, beta y las z de la v4;
  - quintiles extremos, con igual peso;
  - neutral por sector;
  - banda: no se opera si el cambio de peso es menor del 0,1 %.
- Bruto 100 % en cada componente.
- Métrica principal: Sharpe neto de 2020-2026 con t de Newey-West (6 retardos) y DSR.
- Criterio para pasar a la cuenta: Sharpe neto de 2020-2026 de al menos 0,6, t de al menos 2 y correlación con la v4 por debajo de 0,5. Si no se cumple, se descarta la señal: no se reajusta.

## Qué no cubre

- La ejecución real en MT5. El diferencial de los valores pequeños de la lista hacia el cierre está sin medir.
- El coste de préstamo de los cortos.
- Cómo trata el motor de riesgo una cartera con entradas diarias: se espera que bien, porque el riesgo de la cartera es estable.
