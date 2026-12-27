# p51 · Aprender directamente los pesos (CPZ): resultado

**NO PASA: cumple 3 de 4 condiciones.** Única ejecución, código congelado. No se usa en 2012-2026 y se cierra el aprendizaje directo lineal en CPZ.

| Condición | Resultado | |
|---|---|---|
| COSTES mejora a IGUAL >= 0,15 en 1987-2016 | +0,28 | sí |
| p < 0,05 | 0,033 | sí |
| Mejora > 0 en 2004-2016 | +0,04 (error 0,24) | sí |
| Sharpe neto de COSTES >= 0,60 en 2004-2016 | 0,53 | **no** |

| Sharpe neto | 1987-2016 | 1987-2003 | 2004-2016 | Rotación mensual |
|---|---|---|---|---|
| IGUAL | 0,73 | 0,89 | 0,49 | 0,23 |
| PESOS | 1,00 | 1,33 | 0,48 | 0,19 |
| **COSTES** | **1,01** | 1,31 | **0,53** | 0,17 |

- Elegido con 1977-1986: theta 1 para IGUAL; theta 0,5 y z 0,1 para PESOS y COSTES.
- Meter los costes aporta +0,01 (p 0,21): el freno y theta 0,5 ya reducían la rotación.
- La ganancia de aprender es anterior a 2004. Por tramos, COSTES frente a IGUAL: 1987-93 1,21 y 0,55; 1994-2000 1,39 y 1,17; 2001-03 1,37 y 0,92; 2004-07 0,04 y -0,22; 2008-11 0,68 y 0,52; 2012-16 0,76 y 0,89.
- Pesos de 2016: el modelo sube momentum y valor y reparte en menor medida el resto; ningún tema supera el 17 %.
- El error de la diferencia fue 0,16, menor que el 0,23 previsto con placebo.

## Pista posterior (descriptiva)
En los mismos 59 meses (2012-02 a 2016-12), IGUAL en CPZ y p32 en nuestro motor solo tienen una correlación de 0,39, con Sharpe neto de 0,93 y 0,42 (t de la diferencia 1,0: no significativa). Son la misma idea sobre unas 500 grandes de EE. UU., así que se esperaría más parecido. Diferencias conocidas: neutralidad a sector, 100/100 valores frente a unos 500, ejecución un día más tarde, coste, definiciones y fundamentales ausentes (gp_at falta en el 44 %). Queda por medir cuánto explica cada una.
