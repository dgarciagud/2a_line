# p52 · Auditoría: por qué CPZ y nuestros datos se parecen poco

Descriptiva. Solo mide parecido y cobertura, sin rentabilidades medias ni Sharpe. No es una prueba de estrategia. 2012-02 a 2016-12 (59 meses) salvo donde se indica.

## Respuesta
La correlación de 0,39 se explica sobre todo por **qué empresas entran y cómo se construye la cartera**. Los datos de las empresas también difieren, pero frente a un tercero (JKP) los nuestros no salen peores que CPZ.

| Cambio, uno cada vez | Correlación con la cartera IGUAL de CPZ |
|---|---|
| Misma construcción, solo empresas comunes, características de CPZ | 0,88 |
| Lo mismo con nuestras características | 0,68 |
| Misma construcción, nuestras empresas y nuestros datos | 0,61-0,63 |
| + comprar un día más tarde | 0,56 |
| + beta real | 0,55 |
| + neutral a sector | 0,42 |
| + 13 temas y 42 características | 0,46 |
| p32 (100 largos, 100 cortos, costes) | 0,39 |

El orden de los escalones influye en cuánto se atribuye a cada uno.

## Empresas
- Enlazadas por su secuencia de rentabilidades. Separación limpia: error p95 de 0,3 % mensual en las enlazadas y p5 de 2,3 % en las demás.
- CPZ contiene 380 de los 574 tickers nuestros. **Faltan casi todas las financieras (están el 14 %) y las de servicios públicos (6 %)**; en el resto de sectores está el 69-95 %.
- Son el 26 % de nuestras filas. Los resultados de p49 y p51 en CPZ no describen esa parte de p32.

## Características (correlación por empresa, mediana 0,77)
- Iguales o casi: tamaño 0,99, distancia al máximo 0,99, reversión 0,97, momentum 0,94, valor contable/precio 0,91, ventas/precio 0,92.
- No casan: AC 0,02, OA 0,07, DPI2A 0,10, D2P 0,21, CF 0,23. En las cinco, la cartera nuestra se parece más a JKP que la de CPZ (0,34-0,77 frente a -0,10-0,35), así que apunta a definiciones distintas en CPZ, no a un fallo nuestro. No demostrado.
- Nuestras rentabilidades casan con las de CPZ (error mediano 0,016 % mensual en las enlazadas) y las señales de precio van alineadas en fecha.
- Compuesto de 24 características frente a JKP: CPZ 0,69, nuestros datos 0,69.

## Con los años
| | 2012-16 | 2017-21 | 2022-25 |
|---|---|---|---|
| Compuesto nuestro con JKP | 0,61 | 0,44 | 0,57 |
| p32 con JKP | 0,53 | 0,45 | 0,57 |
| Mediana por característica | 0,70 | 0,72 | 0,63 |

La cobertura no empeora: sube con los años. No hay señal de que la caída desde 2017 venga de un deterioro general de los datos. Sí hay características sueltas con parecido muy bajo a JKP en 2022-25: margen (PM) 0,00, devengos (OA) 0,06, rentabilidad operativa (OP) 0,22, ROE 0,29.
Error aproximado de estas correlaciones: 0,1.

## Huecos reales nuestros (2022-26)
| Característica | Resto de sectores | Finanzas y servicios públicos |
|---|---|---|
| gp_at | 0,74 | 0,04 |
| ope_be | 0,76 | 0,51 |
| ebit_sale | 0,80 | 0,48 |
| op_at | 0,84 | 0,53 |
| oaccruals_at | 0,86 | 0,37 |
| capx_gr | 0,93 | 0,56 |
