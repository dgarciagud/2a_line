"""Piloto · referencia vigente de p32: mismas reglas y motor, con la capitalización corregida por p44 (decisión del 2026-12-23).

Los pasos nuevos deben usar de aquí segmentos() y puntuaciones(), no p39.segmentos() ni p39.cargar(), que conservan el dato original para
reproducir p32-p43. Ejecutar este fichero comprueba que la referencia reproduce p44 y escribe results/p32_referencia.json y .csv.
"""
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p44_control_cap as c  # noqa: E402

p39, p28, RES = c.p39, c.p28, c.RES
N_PRUEBAS_MUESTRA = 24      # las acumuladas hasta p42; corregir un dato no es una prueba más


def segmentos():
    return c.corrige()[0]


def puntuaciones(brazo="TODOS"):
    """Como p39.cargar('P') / ('PL'): 13 temas, compuesto y rentabilidad del mes siguiente, con el dato corregido."""
    f = c.PROC / f"puntuaciones_{brazo}.parquet"
    if not f.exists():
        pd.concat([p39.filas(n, x if brazo == "TODOS" else x[x.lista], A, fe) for n, x, A, _, _, fe in segmentos()], ignore_index=True).to_parquet(f)
    return pd.read_parquet(f)


if __name__ == "__main__":
    N = pd.read_csv(RES / "p44_series_netas.csv", index_col=0)
    N.index = pd.PeriodIndex(N.index, freq="M")
    p39.SEG_CACHE, FF = segmentos(), p39.ff_mensual()
    R = {"vigente_desde": "2026-12-23", "definicion": "p32 V0 sin cambios de reglas + capitalización corregida (p44)", "sustituye_a": "p32 V0 con dato original (se conserva para reproducir p32-p43)"}
    for b in ("TODOS", "LISTA_DARWINEX"):
        P = puntuaciones(b)
        s = N[f"{b}_corregida"]
        h = p39.cartera(P, P.composite.where(P.composite.notna()), False)
        R[b] = {"reproduce_p44_max_dif_2017_2026": float((h.neto - s).dropna().abs().max()), "filas": len(P), **{k: float(v) for k, v in p28.met(s).items()},
                "DSR_N24": p28.dsr(s.values, N_PRUEBAS_MUESTRA), "spanning_FF5_Mom": p39.spanning(s, FF)}
    R["sha256"] = {f: hashlib.sha256((c.ROOT / f).read_bytes()).hexdigest() for f in
                   ("src/p32_multitema.py", "src/p33_rotacion.py", "src/p44_control_cap.py", "results/p44_correcciones.csv", "results/p44_series_netas.csv")}
    N[["TODOS_corregida", "LISTA_DARWINEX_corregida"]].rename(columns=lambda k: k.replace("_corregida", "")).to_csv(RES / "p32_referencia.csv")
    (RES / "p32_referencia.json").write_text(json.dumps(R, indent=1, ensure_ascii=False, default=float))
    print(json.dumps(R, indent=1, ensure_ascii=False, default=float))
