# p40 · Multitema ampliado con señales de precio y negociación de OSAP

Preregistro: `results/p40_preregistro.json`. Código: `src/p40_osap_precio.py` (señales y validación) y `src/p40_amplio.py` (prueba).
Tenencias 2012-02..2026-11 (178 meses), motor p32 V0. Comprobación: P32 reproduce p33/p34 V0 en 2012–2021 (diferencia máxima 1e-16).

## Decisión: **NO_AYUDA** (se mantiene P32)

AMPLIO iguala a P32 en Sharpe neto (0,29 frente a 0,29; diferencia +0,00, t 0,02, correlación 0,85).

## L3 neto (motor), brazo TODOS

| Variante | Sharpe neto | t | Rent. anual | Vol | 2012–17 | 2018–21 | 2022–26 | Rotación | Coste anual |
|---|---|---|---|---|---|---|---|---|---|
| P32 | **0,29** | 1,41 | 0,85 % | 2,9 % | 0,56 | 0,04 | 0,22 | 0,29 | 0,69 % |
| AMPLIO | 0,29 | 1,21 | 0,91 % | 3,1 % | 0,52 | −0,32 | 0,49 | 0,36 | 0,84 % |
| AMPLIO_LENTO | 0,32 | 1,36 | 0,96 % | 3,1 % | 0,56 | −0,33 | 0,55 | 0,28 | 0,66 % |
| SOLO_NUEVAS | 0,09 | 0,32 | 0,30 % | 3,3 % | 0,22 | −0,99 | 0,84 | 0,50 | 1,17 % |

Lista de Darwinex (L3 neto): P32 0,22; AMPLIO 0,24; AMPLIO_LENTO 0,20; SOLO_NUEVAS 0,05. Todas las diferencias frente a P32 tienen |t| < 0,6.

## Escalera (Sharpe, TODOS)

| Variante | L0 terciles | L1 100/100 | L2 motor bruto | L3 motor neto |
|---|---|---|---|---|
| P32 | 0,12 | 0,10 | 0,52 | 0,29 |
| AMPLIO | 0,16 | 0,15 | 0,57 | 0,29 |
| AMPLIO_LENTO | 0,29 | 0,32 | 0,53 | 0,32 |
| SOLO_NUEVAS | 0,24 | 0,35 | 0,45 | 0,09 |

## Diagnósticos

- **PBO** (4 variantes, S = 10): 0,94. La variante que gana en una mitad de la muestra suele perder en la otra; es el reflejo de los cambios de régimen.
- **DSR** de AMPLIO con N = 20: 0,22.
- **Alfa frente a FF5 + momentum:** P32 +0,55 %/año (t 0,91); AMPLIO +0,35 %/año (t 0,44).

## Lectura

1. **La amplitud ayuda en las carteras simples, pero no en la cartera operable.** En L0 y L1, añadir señales mejora el Sharpe (L1: 0,10 → 0,15 con AMPLIO, 0,32 con AMPLIO_LENTO, 0,35 solo con las nuevas), en línea con p38. Con el motor (neutral a sector y beta, permanencia, costes) la ventaja desaparece. Las señales nuevas suben la rotación (0,50 solo con las nuevas) y el coste se come el bruto.
2. **Las señales nuevas cambian de signo entre periodos.** Solo con ellas, el neto es −0,99 en 2018–2021 y +0,84 en 2022–2026. AMPLIO hereda ese patrón (−0,32 y +0,49). En el agregado de 15 años se compensa, y por eso no hay mejora.
3. **AMPLIO_LENTO** (sin las seis señales más rápidas) es la mejor variante (0,32), pero solo +0,02 sobre P32 (t 0,18) y es descriptiva: no cambia la decisión.
4. **Balance de p35–p40.** Ni elegir dentro de la familia (p35, p37), ni ponderar con modelos (p39), ni ampliar con más señales de precio (p40) mejoran la cartera neta de p32 en el S&P 500 con nuestro motor. El multitema a igual peso sigue siendo la referencia, con un Sharpe neto de ~0,3 y sin alfa significativo frente a FF5 + momentum.

**Nota posterior (p41):** las ventajas de L0 y L1 frente a P32 no son significativas en L1 (t máximo 1,38) y desaparecen al neutralizar sector y beta: el L1 de P32 sube de 0,10 a 0,45 porque llevaba un sesgo de beta negativa. No es evidencia de que la amplitud añada señal en esta muestra.
