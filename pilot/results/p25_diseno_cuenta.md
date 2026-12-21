# Diseño de la operativa para el DARWIN en Darwinex Zero

Borrador v1, 16-12-2026. Fuentes: documentación oficial de Darwinex Zero leída hoy (www.darwinexzero.com/docs), réplica de Muse1 v4, p22, p24 y p25 (src/p25_escala_darwin.py).

## 1. Qué mide y qué premia Darwinex Zero

| Regla | Dato oficial | Consecuencia para nosotros |
|---|---|---|
| Motor de riesgo | Cada DARWIN se reescala a un VaR mensual objetivo (95 %) entre 3,25 % y 6,5 %, estimado con los últimos 45 días de exposición. El objetivo baja hacia 3,25 % si el VaR actual cae frente al máximo de los últimos 6 meses (regla 2:1). | El DARWIN tendrá una volatilidad anual de 7 % a 14 %, sea cual sea el bruto de la cuenta. El apalancamiento lo pone el motor, no nosotros. |
| Apalancamiento | Cuenta de acciones y ETF al contado: sin apalancamiento. | Bruto máximo 100 % (50 % largo + 50 % corto). No limita al DARWIN, que se escala solo. |
| Posición | Darwinex mide el riesgo por posición, que es la suma de todas las operaciones abiertas a la vez, y tiene en cuenta la correlación. | Una cartera largo-corto neutral tiene un VaR propio bajo, y el motor la multiplica por unas 3 veces. |
| Calibración | Hacen falta 25 decisiones equivalentes en riesgo en un mínimo de 15 días de mercado (límite de 90 días si no hay actividad). | Construir la cartera inicial por tramos durante 3 semanas y vigilar la barra de progreso. |
| DarwinIA SILVER | La nota combina el retorno del mes (22 %), el retorno de los últimos 6 meses (67 %) y la caída máxima de 6 meses (11 %). Con nota ≥ 75 hay asignación virtual mínima de 30.000 €, durante 3 meses, con un 15 % de comisión de éxito. Si en 6 meses no hay asignación, se da un booster de 25.000 €. | Lo que manda es el retorno a 6 meses. |
| DarwinIA GOLD | Más de 8 meses de historial y, por ejemplo, retorno a 1 año > 20 % con retorno/caída > 2,5 (o 25 % a 2 años, 30 % a 3 años…). Esto abre el DARWIN a inversores externos. | Exige un Sharpe muy alto (ver sección 2). |
| Correlación | Debe ser menor de 0,5 con otros DARWIN del mismo usuario. | Solo importa si abres otra cuenta. |
| Costes | Diferencial variable más comisión (0,02 $/acción según la tabla de activos). Los dividendos se abonan o cargan según el lado. | El backtest con precios ajustados ya cobra los dividendos al corto. El coste de préstamo sigue sin confirmar. |

## 2. Qué daría la v4 a escala DARWIN (p25, descriptivo)

p25 traduce las series netas que ya existían. No se elige nada con estos números. La aproximación del motor es mensual: retorno DARWIN = k × retorno de la estrategia.

| Serie | Escala | Retorno anual | Vol | Caída máx. | Meses + | Ventanas 6 m + | Ventanas 12 m que cumplen GOLD |
|---|---|---|---|---|---|---|---|
| v4 2012-2026 | cuenta (sin escalar) | 0,9 % | 4,2 % | −15 % | 53 % | 55 % | 0 % |
| v4 2012-2026 | VaR 6,5 % (k ≈ 3,3) | 2,5 % | 13,7 % | −44 % | 53 % | 55 % | 13 % |
| v4 2012-2026 | VaR 3,25 % (k ≈ 1,6) | 1,5 % | 6,8 % | −24 % | 53 % | 55 % | 5 % |
| p22 2017-2026 | VaR 6,5 % | 3,2 % | 13,7 % | −29 % | 52 % | 52 % | 5 % |
| p24 2018-2021 | VaR 6,5 % | −11,5 % | 13,7 % | −46 % | 34 % | 14 % | 0 % |

La tabla siguiente usa retornos normales e independientes a la escala de VaR 6,5 %:

| Sharpe | Retorno anual medio | P(12 meses cumplen GOLD) | P(6 meses positivos) | Caída mediana en 12 m |
|---|---|---|---|---|
| 0,25 | 3,5 % | 12 % | 55 % | −10 % |
| 0,5 | 7 % | 17 % | 62 % | −9 % |
| 1,0 | 15 % | 33 % | 75 % | −7 % |
| 2,0 | 31 % | 68 % | 92 % | −5 % |

Lectura:
- Con el Sharpe neto que tenemos (unos 0,25, no demostrado), el DARWIN rendiría un 2–4 % al año, con caídas de entre el 25 % y el 45 %.
- Habría seis meses positivos solo algo más de la mitad de las veces.
- Llegar a GOLD sería cuestión de suerte en un buen año, no de consistencia.
- Para una "rentabilidad consistente" en el sentido de Darwinex (6 meses positivos el 75–90 % de las veces) hace falta un Sharpe neto de 1–2.

Ninguna cartera de factores clásicos mensuales que hayamos probado se acerca a eso.

## 3. Propuesta v1: congelar la v4 tal como está

La v4 ya está pensada para esta cuenta: universo de Darwinex, bruto 1, máximo 1 %, sin financiación y costes con precio real. Además está replicada de forma independiente (Sharpe 0,24 frente a 0,24) y p24 no detecta sesgo de supervivencia. No añado ni quito factores: cualquier cambio sería otra selección sobre 2012-2026, que ya está muy usado.

| Elemento | Regla |
|---|---|
| Señal | v4 tal como se replicó: 17 factores, prior OSAP, actualización bayesiana anual el 31 de diciembre y pesos R⁻¹μ con un máximo del 10 %. |
| Universo | Lista de acciones al contado de Darwinex en MT5 el día de la señal, menos las que no admitan corto (p. ej. OTIS) y menos las que el redondeo a acciones enteras deforme (ver más abajo). |
| Cartera | 100 largos y 100 cortos, permanencia de 150, neutral por sector y beta, bruto 100 %, máximo 1 % por valor, banda del 0,125 %. |
| Calendario | Señal con el cierre del último día de mercado de cada mes. Órdenes de mercado en la sesión siguiente, entre las 15:30 y las 15:55 de Nueva York, para acercarse al cierre que usa el backtest. |
| Tamaño | Acciones = redondeo(peso × patrimonio / precio). Si el redondeo cambia el peso más de un 25 %, ese valor no entra ese mes. |
| Sin capas extra | Sin objetivo de volatilidad ni stops: el motor ya escala el riesgo y los stops no estaban en el backtest. |
| Automatización | Un script de Python calcula los pesos y genera un CSV de órdenes. Un EA de MQL5 (o el paquete MetaTrader5 de Python, solo en Windows) las ejecuta en tu ordenador y guarda las ejecuciones para comparar. |

Sobre el redondeo, con 666 valores y una posición típica del 0,5 % del patrimonio:
- con 100.000 $, en 372 valores el error de redondeo supera el 10 % y en 40 la acción vale más que la posición;
- con 250.000 $, son 158 y 7;
- con 1 M$, son 12 y 0.

El saldo de la cuenta decide, por tanto, si la regla del 25 % basta o si hay que bajar a 60 + 60 posiciones. Si fuera necesario, sería un cambio de especificación y se registraría antes de empezar.

## 4. Puesta en marcha

1. **Calibración.** Cartera inicial en 3 tramos iguales durante los primeros 15 días de mercado. Con unos 200 valores por tramo deberían salir las 25 decisiones; si la barra no avanza, añadir un cuarto tramo.
2. **Primer rebalanceo completo:** la señal de fin de mes siguiente.
3. **Registro:**
   - cada mes, guardar la señal, las órdenes, las ejecuciones y el retorno de la cuenta y del DARWIN;
   - comparar el coste real (diferencial + comisión) con el del modelo (0,02 $/precio + 6 pb).

## 5. Reglas de seguimiento (para preregistrar antes del primer día)

- Durante 12 meses no se cambia nada, salvo un error de código demostrado, que se corrige y se anota.
- Revisión y parada si la cuenta (sin escalar) cae más de un 15 %, que es la peor caída de la v4 en 15 años. Pasado ese punto estamos fuera de lo visto en el backtest.
- Con un Sharpe de 0,25, dos años de cuenta real no pueden demostrar nada (harían falta décadas para t = 2). El seguimiento sirve para:
  - detectar fallos de ejecución y costes;
  - comprobar que el retorno cae dentro de la distribución esperada.

  No sirve para validar el alfa.

## 6. Comprobaciones que solo puedes hacer tú en MT5

1. El saldo inicial y la divisa de la cuenta.
2. Qué valores admiten corto y si hay coste de préstamo (en el swap corto de la tabla de activos o en la ficha del símbolo).
3. Si los dividendos se cargan a los cortos en la cuenta al contado.
4. El diferencial típico de 3 o 4 valores pequeños de la lista hacia las 15:45 de Nueva York.
5. El volumen mínimo y el paso de volumen (si admite fracciones de acción).
6. El horario de las acciones al contado en el terminal (GMT+2/+3).

## 7. Expectativa y cómo mejorarla

Lanzar la v4 es la única prueba limpia que queda, porque todo dato hasta 2026 está ya muy usado. Pero lo esperable es un DARWIN casi plano, con caídas grandes.

Para acercarse a un Sharpe de 1 hacen falta más apuestas independientes, no más factores mensuales parecidos. Las vías habituales son:
- señales de horizonte corto (semanal) con costes controlados;
- deriva tras resultados con fechas exactas de publicación;
- combinar con fuentes de retorno poco correlacionadas.

Cada una es una investigación nueva, con su preregistro y con una muestra de validación que empiece en 2027.

Recomendación: arrancar la v4 congelada en enero de 2027 como prueba real, e investigar en paralelo un componente de horizonte corto. Solo se añadiría al DARWIN si supera su propia validación.
