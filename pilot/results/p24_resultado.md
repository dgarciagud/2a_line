# p24 · Sesgo de supervivencia en una cartera tipo v4 (AlgoSeek, 2018-02 a 2021-12, 47 meses)

Preregistro: p24_preregistro.json. Script: src/p24_supervivencia.py. Mismo método en los tres brazos; solo cambia el universo.

| Brazo | Valores/fecha | Ret. anual neto | Vol | Sharpe neto | Sharpe bruto | Caída máx. | Costes/año |
|---|---|---|---|---|---|---|---|
| TODOS (miembros del índice ese mes) | 504 | -3,14 % | 3,87 % | -0,81 | -0,69 | -15,2 % | 0,47 % |
| COTIZAN_HOY (con precio hoy) | 454 | -3,75 % | 3,52 % | -1,06 | -0,94 | -16,6 % | 0,43 % |
| LISTA_DARWINEX (lista Muse1) | 386 | -3,12 % | 3,91 % | -0,80 | -0,70 | -15,2 % | 0,40 % |

Diferencias mensuales (Newey-West, 3 retardos):
- TODOS − LISTA_DARWINEX (principal): -0,03 %/año, t = -0,04, IC95 [-1,5 %, +1,4 %]. Sesgo no detectado.
- TODOS − COTIZAN_HOY: +0,60 %/año, t = 1,02, IC95 [-0,6 %, +1,8 %]. No detectado; el signo va en contra de la inflación.

Control: correlación mensual con el backtest v4 de la réplica de Muse1 en las mismas fechas de 0,82 a 0,88 (v4 en esa ventana: Sharpe -0,36).
Controles de construcción: bruto 1,00, beta 0, sector máximo neto 0,3 %, al menos 95 largos y 95 cortos.

Límites: solo 47 meses (el IC no descarta un sesgo de ±1,5 %/año); 14 de 17 factores; AlgoSeek deja de cubrir un valor cuando sale del índice, así que no se ven las pérdidas posteriores a la salida; las incorporaciones no tienen historial de precios el primer año.
