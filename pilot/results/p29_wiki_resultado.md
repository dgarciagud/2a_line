# p29 · WIKI Prices: cobertura y calidad. Resultado

Plan y criterios: `p29_wiki_plan.md`, fijados el 20-12-2026 antes de descargar. Datos: WIKI/PRICES de Nasdaq Data Link (zip de 463 MB en `data/raw/wiki/`, no se sube). Script: `src/p29_wiki_cobertura.py`. Detalle por ticker: `p29_wiki_cobertura_por_ticker.csv`. Cifras: `p29_wiki_resultado.json`.

## Resultado: pasa los cinco criterios

| # | Medida | Resultado | Umbral | ¿Pasa? |
|---|---|---|---|---|
| 1 | Miembros 2012-01 a 2018-03 con datos en ≥ 90 % de sus días como miembros | 94,1 % de 641; 89,4 % de los 273 que ya no están en el índice | ≥ 90 % y ≥ 80 % | Sí |
| 2 | Salieron del índice y ya no cotizan: la serie llega hasta su salida (−5 días) | 83,8 % de 117 | ≥ 80 % | Sí |
| 3 | Rentabilidad mensual ajustada frente a nuestros precios de supervivientes | 96,7 % de 29.640 meses-acción con diferencia < 1 punto; correlación 0,992 | ≥ 95 % y ≥ 0,99 | Sí |
| 4 | Cierre sin ajustar frente a AlgoSeek 2017-01 a 2018-03 | Mediana 0,0 %; 99,999 % dentro del 1 % (155.903 días-acción) | < 0,1 % y ≥ 98 % | Sí |
| 5 | Series cortadas antes de 2018-03 siendo aún miembros | 0,8 % | ≤ 5 % | Sí |

## Incidencia en el cálculo (corregida)

En la primera ejecución el criterio 3 dio una correlación de 0,988 y no pasaba. La causa era un fallo del script, no de los datos: `pct_change` de pandas rellenaba hacia delante los precios que faltaban y fabricaba rentabilidades falsas en los huecos. Se corrigió (`fill_method=None`) sin tocar el umbral, y la correlación pasó a ser 0,992. Las dos ejecuciones quedan descritas aquí.

## Puntos débiles que hay que tener en cuenta

- **Deslistadas de 2012-2013:** WIKI solo cubre hasta la salida a 8 de 17 (2012) y a 8 de 14 (2013). De 2014 a 2018 la cobertura es casi completa (85 de 86).
- **Escisiones y fusiones:** de las 12 discrepancias de más de 20 puntos, casi todas coinciden con escisiones o fusiones (AAL 2013, TMUS 2013, MDLZ 2012, XRX 2017, HPE 2017, LDOS 2016, CAG 2016, VNO 2017, VTR 2015, CB 2016, KLAC 2014). El ajuste de WIKI o el de nuestros precios no las recoge bien. Afectan a muy pocos meses-acción, pero pueden pesar en una cartera larga-corta.
- **Rentabilidad al deslistarse:** WIKI no trae el pago final de una fusión o liquidación; la serie acaba en el último cierre.

## Siguiente paso posible

Usar WIKI (2012-01 a 2018-03) junto con AlgoSeek (2017-2021) para el contraste de supervivencia de la v4 y de B en 2012-2021, con preregistro nuevo. Hace falta además buscar los CIK de las deslistadas para sacar sus fundamentales de EDGAR.
