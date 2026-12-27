# p65 · Universo de acciones de Darwinex Zero (24-12-2026)

Descriptivo, sin rentabilidades. Lista completa, una fila por acción: `results/p65_universo_darwinex.csv`.

**Fuente.** Tabla oficial de condiciones de darwinex.com (24-12-2026). La ayuda de Darwinex Zero dice que las acciones al contado son "the same range available in CFD format". La misma ayuda habla de "approx 800" acciones; la tabla tiene 665.

## Composición
| Grupo | Acciones |
|---|---|
| Lista total | 665 |
| Ya en el panel de p32 (S&P 500) | 419 |
| **Adicionales** | **246** (44 estuvieron antes en el S&P 500) |

El 14-12-2026 eran 667: han salido IRDM y MKTX, las dos sin cotización reciente. Ninguna alta. Solo OTIS figura sin cortos.

## Adicionales
- Tamaño: mediana 7.600 M$ (10-90 %: 2.200-19.300 M$). Volumen diario mediano 96 M$; 34 por debajo de 50 M$ y 4 por debajo de 20 M$ (oct-nov 2026).
- Puesto por tamaño: 33 entre las 500 primeras, 134 en 501-1000, 57 en 1001-1500, 15 más abajo, 7 sin puesto. Aproximado: en el orden faltan extranjeras y algunas grandes (V, C, BRK).
- Sector: industria 72, tecnología 41, finanzas 35, comercio 29, salud 27, servicios públicos 3, energía 1, otros 36, sin dato 2. Ningún REIT.

## Cobertura del mercado por tamaño
| Puesto | En Darwinex |
|---|---|
| 1-250 | 87 % |
| 251-500 | 71 % |
| 501-750 | 48 % |
| 751-1000 | 25 % |
| 1001-1250 | 14 % |
| 1251-1500 | 8 % |

No es "las siguientes por tamaño": es una selección.

## La lista parece fijada hacia la primavera de 2020
De las 500 mayores, 46 tienen su primer precio después de junio de 2019 (algunas por cambio de nombre) y solo 5 están: NET, DDOG, CARR, OTIS y COIN. De las que ya cotizaban, está el 86 %. Es una deducción; no hay copia antigua de la lista.

Consecuencias:
1. Usar la lista de hoy antes de 2020 tiene sesgo: elige empresas que en 2020 ya eran conocidas y que han sobrevivido hasta 2026.
2. Desde mediados de 2020 el sesgo es solo el de las desaparecidas.

## Regla propuesta (sin aprobar)
- **Para operar:** lista oficial del día, solo acciones, sin ARCC (es un fondo de préstamos), con corto permitido, volumen diario mediano de 3 meses >= 20 M$ y precio >= 5 $. Hoy deja 240 de las 246 (salen ARCC, CABO, FMC, FOXF, HELE y OMCL).
- **Para 1987-2011:** no se puede usar la lista. Se usarían los puestos 501-1000 por tamaño de cada mes, como aproximación.

## Pendiente
- La ayuda dice que todas las cuentas Zero tienen swaps "where they apply". La tabla de CFD marca -0,02 en largos y +0,01 en cortos. Confirmar en MT5 que en la cuenta de acciones al contado son cero.
- Copias antiguas de la lista (web.archive.org): el sitio no se puede habilitar en este entorno. Alternativa: pedir a Darwinex el historial de altas y bajas.

## ¿Es un índice? (p66, 25-12-2026)
No. Se comparó la lista con las carteras de los ETF del S&P 500, S&P 400, S&P 600 y Russell 1000 (N-PORT de la SEC, 31-3-2020). Base: 1.100 empresas no inmobiliarias de las 1.500 mayores de VTI que siguen cotizando.

| Volumen diario mediano, 2.º semestre de 2019 | Empresas | En Darwinex |
|---|---|---|
| < 20 M$ | 314 | 8 % |
| 20-30 M$ | 115 | 32 % |
| 30-50 M$ | 139 | 72 % |
| 50-100 M$ | 185 | 81 % |
| > 100 M$ | 347 | 95 % |

| Índice | En Darwinex |
|---|---|
| S&P 500 | 92 % |
| S&P 400 | 49 % |
| S&P 600 | 5 % |
| Solo Russell 1000 | 67 % |

- Acierto fuera de muestra: volumen 83,3 % (AUC 0,886), índices 81,0 % (0,821), los dos juntos 83,4 % (0,880). Con el volumen, el índice no añade.
- Inmobiliarias (REIT): 5 de 70 (AMT, CCI, PLD, PSA, SPG).
- Quedan fuera sin explicación unas 30 líquidas (SNAP, LULU, PSX, AAL, HSY...). MKTX estuvo hasta diciembre de 2026.
- El trimestre del corte no se puede fechar con el volumen: el acierto sube despacio de 2017 a 2021 y luego se aplana.
- Solo empresas supervivientes; la regla exacta de Darwinex no es pública.
