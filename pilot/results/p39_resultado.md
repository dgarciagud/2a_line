# p39 · Escalera de modelos de la fase 4 de la 2.A con los 13 compuestos como entradas

Preregistro: `results/p39_preregistro.json` (congelado antes de ajustar ningún modelo). Código: `src/p39_escalera.py`.
Fuera de muestra: tenencias 2017-01..2026-11 (119 meses), walk-forward anual con ventana creciente y purga de 1 mes.

## Decisión: **SE_MANTIENE_P32**

Ningún escalón supera al promedio a igual peso (M0). El escalón final es M0: ningún ΔIC llega a t ≥ 2, y todos los modelos con pesos aprendidos rinden peor que M0 en IC y en cartera.

## IC por fecha (Spearman, todo el universo)

| Escalón | IC medio | t NW | ΔIC frente a M0 | t |
|---|---|---|---|---|
| M0 promedio (p32) | 0,004 | 0,57 | — | — |
| M1 FM-Lewellen | −0,012 | −0,88 | −0,016 | −1,26 |
| M2 OLS agrupada | −0,013 | −1,17 | −0,017 | −1,68 |
| M3 ridge | −0,013 | −1,00 | −0,017 | −1,44 |
| M4 LightGBM | 0,003 | 0,49 | −0,001 | −0,09 |

Escalones consecutivos: M2−M1 −0,001 (t −0,23); M3−M2 +0,000 (t 0,09); M4−M3 +0,016 (t 1,62).

## Cartera con el motor (L3, Sharpe)

| Escalón | TODOS neto | t | bruto | rotación | 2017–21 | 2022–26 | LISTA neto | LISTA 2022–26 |
|---|---|---|---|---|---|---|---|---|
| M0 | **0,23** | 0,89 | 0,43 | 0,29 | 0,24 | 0,22 | **0,32** | 0,41 |
| M1 | −0,16 | −0,55 | −0,01 | 0,35 | −0,61 | 0,20 | −0,24 | 0,18 |
| M2 | −0,27 | −0,81 | −0,03 | 0,41 | −0,80 | 0,24 | −0,19 | 0,48 |
| M3 | −0,11 | −0,35 | 0,07 | 0,37 | −0,50 | 0,34 | −0,25 | 0,22 |
| M4 | 0,08 | 0,27 | 0,41 | 0,40 | −0,49 | 0,69 | 0,21 | 0,83 |

- Diferencia frente a M0 con volatilidad igualada (TODOS): t entre −1,22 (M2) y −0,36 (M4). La correlación con M0 es de solo 0,24–0,47: los modelos construyen carteras distintas, no versiones afinadas del promedio.
- Ruido numérico del motor: con perturbaciones de 1e-12 en la señal, el Sharpe de M0 varía entre 0,230 y 0,239 (rango 0,008).
- Largo-corto por deciles a igual peso, con 10 pb por operación: M0 0,04 bruto y −0,16 neto; M4 0,17 y −0,13; M1–M3 entre −0,42 y −0,48 bruto. La rotación de los deciles es de 1,7–2,2 al mes.

## Diagnósticos

- **Patrón temporal:** los modelos aprendidos fracasan en 2017–2021 (Sharpe neto de −0,5 a −0,8). Para entonces solo habían visto 2012–2016, el periodo bueno del piloto (p32: 0,56 en 2012–17 y 0,04 en 2018–21). En 2022–2026 se recuperan: M4 alcanza 0,69 en TODOS y 0,83 en LISTA. Ese es el sobreajuste a régimen que se temía; con 5–15 años no se aprenden pesos estables.
- **FM multivariante 2012–2026:** ningún tema tiene |t| ≥ 2. Los mayores son Profit Growth (+1,52), Size (−1,58) y Momentum (+1,16).
- **Valor de cada compuesto:** quitar un tema del ridge no cambia el IC de forma significativa. El mayor efecto es Investment (t −1,96: el modelo va mejor sin él).
- **Ridge:** elige α = 10.000 en 8 de 10 años, es decir, encoge casi del todo y se queda con la dirección de las covarianzas univariantes. Aun así pierde frente a M0.
- **M1 frente a M2:** la correlación de predicciones es 0,90, por debajo del control preregistrado (> 0,95). La revisión posterior no muestra error de código: los coeficientes son casi nulos (norma ≈ 0,005), y rellenar faltantes con 0 y la distinta ponderación entre meses cambian su dirección. Con filas completas la correlación de coeficientes es 0,90–0,96, y M2−M1 tiene ΔIC −0,001 (t −0,23).
- **Ventana móvil de 10 años** (sensibilidad, 2023–2026): IC M1 −0,011, M2 −0,009, M3 −0,007 y M4 +0,006, frente a −0,003, +0,001, −0,000 y +0,009 con la ventana creciente. No cambia la conclusión.
- **Alfa del L3 neto de M0 frente a FF5 + momentum:** +0,56 %/año (t 0,72), con betas pequeñas (RMW 0,14, Mom 0,08).
- **PBO** (M0–M4, S = 10): 0,40. **DSR** del mejor (M0) con N = 19: 0,13.
- **SHAP:** no se calcula, porque M4 no se aceptó.
- **Comprobaciones:**
  - M0 sobre los tramos completos reproduce exactamente p33/p34 V0 en 2017–2021 (diferencia máxima 1e-16).
  - Frente a p36 R0 (2022–2026), la correlación es 0,999 y la diferencia máxima 0,17 %. Se debe a la sensibilidad numérica del motor, porque p36 calcula el compuesto por otro camino.

## Lectura

1. **El IC del compuesto en todo el universo es casi cero** (0,004), y sin embargo la cartera neutral a sector y beta con 100 nombres por lado gana 0,23 neto. La señal útil está en los extremos y después de neutralizar, no en el orden de todo el universo. Un modelo entrenado para maximizar el orden en el universo completo optimiza algo que apenas tiene información.
2. **Con IC por tema de ±0,003 y 15 años de datos, aprender pesos es aprender ruido.** Es el resultado clásico de DeMiguel, Garlappi y Uppal (2009): el 1/N gana a la combinación estimada cuando la señal es débil frente al error de estimación. Coincide con p35 y p37: elegir o ponderar no ayuda; promediar mucho sí (p38).
3. **El buen 2022–2026 de LightGBM no es evidencia.** Ese periodo ya se vio en p36, el modelo perdió 2017–2021 entero y su diferencia con M0 no es significativa. Elegirlo ahora sería elegir con el holdout.
4. Se mantiene p32 (M0) como señal de la cartera. La siguiente mejora razonable no es otro modelo, sino más amplitud: las ~50 señales OSAP de precio y negociación construibles con datos diarios, como indicó p38.
