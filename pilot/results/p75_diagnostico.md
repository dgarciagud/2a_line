# p75 · Por qué falla p73 desde septiembre de 2023 (26-12-2026)

Descriptivo: mismo modelo, ninguna cartera nueva, no suma prueba. Cortes y grupos mirados después de conocer el resultado: son hipótesis, no demostraciones.
Método: TreeSHAP exacto de cada predicción (reproduce el IC de p73, dif. 1e-16), cruzado con lo ocurrido en TODAS las empresas, no solo en las peores operaciones. Idea de partida: notebook 19/05 de S. Jansen. Código: p75_explica.py, p75_diagnostico.py, p75_control.py.

## 1. Qué señales (aportación al IC x100; suman el total)
| | 2004-2016 | 2017-2020.06 | 2020.07-2023.08 | 2023.09-2026.11 |
|---|---|---|---|---|
| tamaño | 0,0 | -1,2 | 1,3 | -1,0 |
| reversión a un mes | 0,9 | 1,4 | 1,1 | -0,6 |
| trimestrales | 0,7 | 2,2 | -0,4 | -0,6 |
| momentum | 0,7 | 1,0 | 0,1 | 1,3 |
| valor | 0,2 | -1,8 | 0,7 | 0,8 |
| riesgo bajo | 0,5 | 0,2 | 0,3 | -0,1 |
| inversión y devengos | 0,2 | 0,1 | 0,5 | 0,1 |
| calidad | 0,3 | 0,2 | 0,0 | 0,1 |
| deuda y caja anual | 0,0 | -0,1 | 0,1 | 0,2 |
| **total** | **3,3** | **2,0** | **3,8** | **0,3** |

Tamaño: t del cambio -2,7 (9 familias miradas: sugerente, no concluyente). Reversión: -1,1. El peso de cada familia en el modelo no cambia.

## 2. Dónde (rentabilidad bruta anual frente a la media del universo)
Compras 6,1 % -> 0,9 %; cortos 4,7 % -> -2,1 %. Fuera del S&P 500 7,3 % -> 1,2 %; dentro 3,5 % -> -2,4 %. Grandes 5,9 % -> -2,5 %; pequeñas 4,9 % -> 1,3 %. Costes 1,8 % al año, sin cambios.

## 3. No son unas pocas operaciones
Desde 2023-09, 10 peores acciones -15,1 puntos y 10 mejores +14,9. Aciertos por operación 51,8 % -> 49,5 %. Las 100 peores y las 100 mejores operaciones tienen el mismo perfil SHAP (reversión 0,42 y 0,44; momentum 0,56 y 0,63; trimestrales 0,37 y 0,40).

## 4. Los años buenos, probablemente inflados por la lista de hoy
- IC x100 (error) dentro de grupo: S&P 500 de cada momento 2,0 (1,7), 1,8 (1,5) y 0,5 (1,9); fuera, 6,1 (1,6) -> 0,8 (1,7).
- 98 % de las 123 empresas del quintil pequeño de 2020-07 siguen en la lista en 2026-11. Ese quintil ganó 11 % anual a la media hasta 2023-08; el factor público de tamaño, 2 %.
- Del S&P 500 de 2020-07 solo hay 386 empresas en la lista operable (también por otros filtros).
- No está demostrado ni cuantificado: en CPZ 2005-2011 el mismo sesgo solo sumaba 0,04-0,08 de Sharpe a LightGBM.

## 5. Azar
Si el Sharpe real fuera 0, un segundo tramo tan malo (-0,52) saldría el 18 % de las veces; si fuera 0,56, el 3 %. IC de los últimos 39 meses 0,28 (x100): por debajo de cualquier ventana igual desde 2004 (mínimo 0,42).

## 6. Factores públicos (2023-09..2026-10)
R² 0,26; momentum (beta 0,19) aporta +1,1 % y rentabilidad empresarial RMW (beta 0,21) -1,5 %; alfa -1,1 % (t -0,3). No es una apuesta oculta a un factor.

## Conclusión
Dos causas probables: tamaño y reversión dejaron de funcionar, y el Sharpe de 2,14 del primer tramo no era representativo. Quitar ahora esas señales sería ajustar a lo ya visto: no se adopta nada.

## 7. Cada factor por separado (p75_factores.py, tabla completa en p75_factores.csv)
IC x100 con signo de la literatura, sin modelo ni costes; familia = media simple de sus señales.

| | 2004-2016 | 2017-2020.06 | 2020.07-2023.08 | 2023.09-2026.11 (t) | Quintil bueno - malo, último tramo, % anual (t) |
|---|---|---|---|---|---|
| valor | 0,8 | -6,7 | 2,7 | 3,2 (1,5) | 4,1 (0,5) |
| momentum | 1,3 | 2,5 | 0,0 | 3,0 (1,0) | 3,0 (0,3) |
| riesgo bajo | 1,1 | 3,4 | 1,7 | 2,0 (2,1) | -9,8 (-0,9), no ajustado por beta |
| inversión y devengos | 0,0 | -1,4 | 1,8 | 1,9 (1,7) | 6,8 (1,9) |
| deuda y caja anual | 0,9 | 4,1 | -0,1 | -0,2 (-0,2) | 3,7 (0,8) |
| trimestrales | 0,9 | 4,1 | 0,5 | -0,5 (-0,3) | -0,4 (-0,1) |
| calidad | 1,8 | 4,5 | 0,9 | -0,8 (-0,8) | -4,9 (-1,2) |
| reversión | 1,2 | 2,0 | 1,2 | -1,3 (-0,6) | -8,6 (-0,9) |
| tamaño | 0,3 | -3,4 | 2,4 | -3,2 (-1,7) | -2,6 (-0,4) |

Ninguna familia es concluyente en 39 meses. Reversión y tamaño son el 26 % del empuje del modelo; momentum, el 15 %.
