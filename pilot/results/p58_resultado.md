# p58 · Predecir y optimizar frente a aprender la cartera (CPZ): EMPATE, se mantiene DIRECTO (24-12-2026)

Código congelado, una única ejecución. Enmienda previa a ver nada real: la regresión recibe el mismo freno hacia partes iguales que p51 (ver preregistro).

| Sharpe neto | 1987-2011 | 1987-2003 | 2004-2011 |
|---|---|---|---|
| **LINEAL_OPT (dos pasos, principal)** | 1,06 | 1,54 | **0,13** |
| DIRECTO (p51) | 1,05 | 1,31 | 0,38 |
| LINEAL_REG (misma predicción, regla) | 0,90 | 1,05 | 0,51 |
| IGUAL_OPT (partes iguales + optimizador, descriptiva) | 0,87 | 1,02 | 0,52 |
| IGUAL (partes iguales, regla) | 0,69 | 0,89 | 0,22 |

| Condición | Resultado | |
|---|---|---|
| Gana a DIRECTO >= 0,10 en 1987-2011 | +0,01 (error 0,20) | no |
| p < 0,05 | 0,49 | no |
| Gana a DIRECTO en 2004-2011 | -0,25 (error 0,24) | no |
| Gana a LINEAL_REG en 1987-2011 | +0,16 (error 0,18) | sí |

- El optimizador ayuda a la predicción lineal hasta 2003 (+0,49, p 0,009) y la perjudica después (-0,38, error 0,23).
- Con partes iguales ayuda en los dos tramos: +0,13 y +0,29, sin ser concluyente (p 0,23 y 0,13). Va en la dirección de R2 y R3 de p45, pero el optimizador completo de p45 (R1) no ayudó. Era descriptiva: no se adopta.
- Elegido con 1977-1986: LINEAL_OPT gamma 100, kappa 0,25; IGUAL_OPT 30 y 0,25; LINEAL_REG theta 0,5. Sharpe de LINEAL_OPT en esos años 2,45, y 0,13 en 2004-2011.
- Riesgo: el modelo de características (0,91 de la varianza de la diagonal con señales al azar). PCA con datos mensuales fue peor que la diagonal. Real/prevista 0,96.

Decisión: DIRECTO sigue siendo el modelo aprendido que se lleva sobre el papel. Se cierra la comparación en CPZ. 2012-2026 no se ha usado.
