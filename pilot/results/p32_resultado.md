# p32 · Cartera multitema a igual peso con el motor propio: resultado

Archivos:
- Preregistro: `p32_preregistro.json`.
- Script: `src/p32_multitema.py`.
- Cifras: `p32_resultado.json`, `p32_series_mensuales.csv` y `p32_temas_L0.csv`.
- Registro de la ejecución: `p32_log.txt`.

Muestra:
- Miembros del S&P 500 en cada fecha, incluidas las empresas que dejaron de cotizar.
- Señales de 2012-01 a 2021-11: 119 meses.
- Tramos de datos: WIKI de 2012 a 2017 y AlgoSeek de 2018 a 2021.
- Valores por fecha: unos 485 (WIKI) y 504 (AlgoSeek).

## Decisión según la regla preregistrada: COMPONENTE_CANDIDATO, por poco margen

Se cumplen las dos condiciones:
- Sharpe neto de L3 (todas las acciones del índice): **0,33**, frente al mínimo de 0,30.
- Diferencia de la lista de Darwinex menos todas: −0,21, frente al máximo de +0,30.

Según el preregistro, el paso siguiente es diseñar la combinación con otras fuentes de rentabilidad y hacer seguimiento en papel. No pasa a dinero real.

## Escalera (todas las acciones, 2012-2021)

| Paso | Sharpe | t (NW 6) | Rentabilidad anual | Volatilidad anual | Máxima caída |
|---|---|---|---|---|---|
| L0 estilo JKP (terciles ponderados por capitalización) | 0,43 | 1,56 | 0,28 % | 0,66 % | −1,4 % |
| L1 compuesto, 100/100, sin neutralizar | 0,11 | 0,39 | 0,33 % | 3,12 % | −7,7 % |
| L2 motor, bruto | **0,60** | 2,31 | 1,65 % | 2,76 % | −3,6 % |
| **L3 motor, neto (principal)** | **0,33** | 1,27 | 0,91 % | 2,76 % | −4,8 % |
| L3 con 3 pb de diferencial | 0,41 | 1,59 | 1,14 % | 2,76 % | −4,3 % |

Lectura:
- **De L0 a L1** se pierde por beta, no por la forma de agregar las señales. L1 queda con beta −0,05 en un mercado muy alcista. Sin esa beta, su Sharpe sería 0,35 (cálculo descriptivo, no preregistrado).
- **De L1 a L2**, neutralizar sector y beta *mejora* el resultado. La neutralidad no es lo que destruye la prima.
- **De L2 a L3**, los costes se llevan unas 0,27 de Sharpe. La rotación es del 30 % mensual y el coste del 0,74 % anual. **Los costes son la principal pérdida de implementación.**

## Subperiodos y sensibilidades (L3 neto)

| | Sharpe L3 | t |
|---|---|---|
| 2012-2017 (WIKI) | 0,56 | 1,72 |
| 2018-2021 (AlgoSeek) | **0,04** | 0,09 |
| Sin 2012-2013 | 0,33 | 1,15 |
| Lista de Darwinex (todo el periodo) | **0,12** | 0,47 |
| Lista de Darwinex con 3 pb | 0,20 | 0,78 |

- La lista de Darwinex tiene unos 310-390 valores por fecha. La regla solo vigilaba que no apareciera un sesgo de supervivencia al alza, y no lo hay.
- Pero **en el universo realmente operable el resultado es más pobre**. Lo mismo ocurrió con la v4 en p30.

## Comparación con la v4, misma muestra

La v4 neta (todas las acciones) dio −0,01; el multitema a igual peso da 0,33. Los 14 factores y los pesos bayesianos de la v4 eran parte del problema.

## Validación de las aproximaciones frente a JKP

- La correlación mensual de L0 con el multitema de JKP (media de mega y large) es **0,62**, por encima del umbral de 0,5: las aproximaciones son válidas.
- En los mismos meses, JKP da Sharpe 0,61 y nuestro L0, 0,43.
- Correlación por tema:

  | Grado | Temas |
  |---|---|
  | Alta | Momentum 0,87; bajo riesgo 0,82; inversión 0,78; valor 0,76 |
  | Media | Calidad 0,73; crecimiento de beneficios 0,72 |
  | Débil | Rentabilidad 0,39; tamaño 0,45; devengos 0,48 |
  | Nula | Estacionalidad −0,04 |

## Temas sueltos en L0 (2012-2021, solo descriptivo; elegirlos ahora sería sesgo de selección)

| Signo | Tema y Sharpe |
|---|---|
| Positivos | Emisión de deuda 0,53 (t 2,0); bajo apalancamiento 0,50; calidad 0,46; rentabilidad 0,32; reversión 0,29 |
| Planos o negativos | Valor −0,27; devengos −0,28; bajo riesgo −0,12; inversión −0,07; momentum −0,02; tamaño 0,02 |

## Avisos

1. **El aprobado es justo:**
   - el Sharpe supera el umbral por 0,03 y tiene t de 1,27;
   - el error típico del Sharpe ronda 0,32;
   - el resultado viene casi todo de 2012-2017; en 2018-2021 es prácticamente cero, en línea con el declive visto en p31.
2. **Rentabilidad absoluta pequeña:** volatilidad del 2,8 % y rentabilidad neta del 0,9 % anual. Sin apalancamiento no sostiene un Darwin por sí sola.
3. **Universo operable más débil:** en la lista de Darwinex el Sharpe neto baja a 0,12 (0,20 con 3 pb).
4. **No es fuera de muestra para las primas:** ya conocíamos p31. La única prueba limpia es el seguimiento en papel.

## Correcciones de cálculo (sin cambiar parámetros)

- El texto del chat decía 41 características; el preregistro lista 42, y son las que se usan.
- Se corrigió una columna de beta duplicada al montar la puntuación.

Historia de precios del tramo 2:
- 526 de los 629 valores de AlgoSeek tienen historia de WIKI unida por CIK.
- Los demás no tienen las características de largo plazo al principio de 2018.
