# p31 · Diagnóstico: ¿queda prima de factores en grandes compañías de EE. UU. desde 2012? Resultado

Preregistro: `p31_preregistro.json`. Script: `src/p31_diagnostico.py`. Cifras: `p31_resultado.json`.

Datos:
- **JKP:** 153 factores, grupos mega y large.
- **OSAP 2026.10:** cartera LS con filtro de tamaño mayor que el percentil 20 de la NYSE, y deciles ponderados por capitalización.

Todo es **bruto**, de 2012-01 a 2025-12.

## Diagnóstico según la regla preregistrada: INTERMEDIO

No se cumple "el problema es el mercado": el multifactor tiene Sharpe 0,61, por encima del límite de 0,3. Tampoco "hay prima aprovechable": de media solo 1 tema tiene t > 2, cuando se pedían 3. **Los factores sueltos casi han dejado de funcionar en grandes compañías, pero una combinación diversificada aún conservaba una prima bruta moderada, menguante en los últimos años.**

## Cifras clave (JKP, media de mega y large)

| | 1990-2011 | 2012-2025 | 2012-2018 | 2019-2025 |
|---|---|---|---|---|
| % de factores con t > 2 | 26 % | **7 %** | 12 % | **0 %** |
| Sharpe medio por factor | 0,26 | 0,16 | 0,23 | 0,11 |
| Multifactor (media de los 13 temas) | 0,86 (t 3,5) | **0,61** (t 2,0) | 1,08 (t 3,9) | **0,40** (t 0,9) |
| Temas con t > 2 | 5 | 1 | 1 | 0 |

Por grupo de tamaño en 2012-2025:
- multifactor: mega 0,52 (t 1,8) y large 0,62 (t 2,0);
- factores con t > 2: 7 % en mega y 5 % en large.

OSAP lo confirma:

| Filtro | Factores con t > 2 | Sharpe medio | Multifactor | Antes de 2012 |
|---|---|---|---|---|
| Tamaño > percentil 20 de la NYSE | 12 % | 0,17 | 0,80 | 0,37 de Sharpe medio y 1,15 de multifactor |
| Deciles ponderados por capitalización | 12 % | 0,08 | 0,57 | — |

## Por temas (2012-2025, Sharpe bruto)

| Tema | Mega | Large | Prima reciente / prima 1990-2011 |
|---|---|---|---|
| Emisión de deuda | 0,46 | 0,62 (t 2,1) | 0,49 |
| Momentum | 0,26 | 0,43 (t 2,2) | 0,74 |
| Calidad | 0,37 | 0,41 | 0,67 |
| Crecimiento de beneficios | 0,41 | 0,28 | 0,84 |
| Rentabilidad | 0,37 | 0,22 | 0,37 |
| Bajo apalancamiento | 0,30 | 0,02 | — |
| Inversión | 0,05 | 0,25 | 0,26 |
| Valor | 0,02 | 0,16 | 0,22 |
| Bajo riesgo | −0,14 | 0,13 | 0,01 |
| Estacionalidad | −0,13 | 0,22 | 0,04 |
| Reversión a corto plazo | 0,02 | 0,24 | 2,88 (prima previa casi nula, cociente poco informativo) |
| Devengos | 0,02 | −0,06 | negativa |
| Tamaño | −0,04 | −0,11 | negativa |

## Los 17 factores de la v4 (OSAP, 2012-2025)

- Sharpe medio por factor: 0,23 (filtro de tamaño) y 0,15 (ponderado por capitalización). Solo 2 de los 17 tienen t > 2.
- Combinados a igual peso: Sharpe bruto de 0,47-0,49 (t 1,4).

## Lectura

1. **El mercado explica gran parte del problema.**
   - En grandes compañías, solo el 7 % de los factores tiene una prima significativa desde 2012, frente al 26 % antes. Desde 2019 no hay ninguno.
   - Valor, bajo riesgo, devengos, tamaño y estacionalidad han perdido casi toda su prima.
2. **Pero no todo:** una combinación amplia y elegida por la teoría seguía dando un Sharpe bruto de 0,5-0,8. Aguanta momentum, calidad, rentabilidad, crecimiento de beneficios y emisión de deuda.
3. **Costes:** el neto será menor. En grandes compañías, del orden de 0,1-0,3 de Sharpe menos según la rotación.
4. **La tendencia es a la baja:** en 2019-2025 el multifactor baja a 0,40, con t 0,9.
5. **Comparación con la v4:** la v4 neta en el universo Darwinex (0,24) está por debajo de lo que daría la media simple de sus propios factores (0,48 bruto). Diversificar más y con pesos más simples podría recuperar parte.

## Avisos

- Todo es bruto. Son carteras de terciles (JKP) o deciles (OSAP), sin neutralidad por sector ni por beta y sin nuestros costes.
- 168 meses: el error típico del Sharpe ronda 0,27.
- Elegir ahora los temas que han aguantado en 2012-2025 sería sesgo de selección. Cualquier cartera nueva debe fijarse por la teoría (por ejemplo, todos los temas a igual peso) y validarse aparte.
- Desviación documentada: las carteras por tamaño de la web de JKP vienen sin signo ("alto menos bajo"). Se firmaron con las direcciones oficiales v0 de JKP, comprobando la coherencia con datos anteriores a 2012.
- JKP tiene licencia CC BY-NC 4.0: sirve para investigación, no para un uso comercial directo de sus datos.
