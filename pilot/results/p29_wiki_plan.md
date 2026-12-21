# p29 · Comprobación de cobertura y calidad de WIKI Prices (Nasdaq Data Link)

Fijado el 20-12-2026, antes de descargar o mirar los datos. Es una comprobación de datos, no un backtest: si no pasa, WIKI no se usa para el contraste de supervivencia.

## Objetivo

Decidir si WIKI Prices (1962 a marzo de 2018, con deslistadas) sirve para ampliar el contraste sin sesgo de supervivencia a 2012–2018. Unido a AlgoSeek (2017–2021), daría 2012–2021.

## Universo

Todas las tickers que fueron miembros del S&P 500 entre el 1-1-2012 y el 27-3-2018, según la composición histórica de `data/raw/sp500_components.csv` (fja05680): 640 tickers, de las que 272 no están en el índice hoy.

Para cruzar con WIKI, las tickers se normalizan quitando `.`, `_` y `-`. Riesgo conocido: una misma ticker reutilizada por otra empresa.

## Criterios (todos deben cumplirse)

| # | Medida | Umbral |
|---|---|---|
| 1 | Miembros con datos WIKI en al menos el 90 % de sus días de cotización como miembros dentro del periodo | ≥ 90 % de los 640 y ≥ 80 % de los 272 que salieron |
| 2 | Miembros que salieron del índice y no están en nuestros precios actuales (posibles deslistadas): la serie WIKI llega hasta 5 días hábiles antes de su salida del índice o más tarde | ≥ 80 % |
| 3 | Calidad frente a nuestros precios de supervivientes, rentabilidad mensual ajustada de 2012-01 a 2018-02 | ≥ 95 % de los meses-acción con diferencia < 1 punto y correlación ≥ 0,99 |
| 4 | Calidad frente a AlgoSeek, cierre sin ajustar de 2017-01-03 a 2018-03-27 | Mediana de la diferencia relativa < 0,1 % y ≥ 98 % de los días-acción dentro del 1 % |
| 5 | Series que se cortan antes de 2018-03-01 siendo aún miembros del índice | ≤ 5 % |

Se informa además: número de deslistadas cubiertas por año de salida, último día con datos y casos de tickers reutilizadas detectados.

## Decisión

- **Si pasa:** se preregistra el contraste de supervivencia de la v4 y de B (y de los grupos Software y Farmacéuticas, marcados como exploratorios) en 2012–2021. Brazos: todos los miembros frente a la lista Darwinex de hoy.
- **Si no pasa:** se informa qué criterio falla y WIKI no se usa.

## Limitaciones conocidas de antemano

- WIKI no trae la rentabilidad del día de deslistado (por ejemplo, el pago final de una fusión).
- WIKI es una base colaborativa y su calidad empeoró en los últimos años antes de congelarse.
