"""p60: puntuaciones de los 13 temas de p32 (sin cambios) por CIK y fecha, y peso de p32 en la misma fecha."""
import sys
import numpy as np
import pandas as pd
import p32_multitema as p32
import p32_referencia_v2 as ref
D = p32.ROOT / "data/processed/p60"
F = []
for tramo, x, A, PX, sector, fechas in ref.segmentos():
    if pd.Timestamp(fechas[-1]) < pd.Timestamp("2019-09-01"):
        continue
    o, T = p32.puntua(x)
    r = p32.periodos(A, fechas)
    F.append(pd.concat([o[["ticker", "date", "sector", "mktcap", "lista", "composite", "beta"]], T, o[p32.CHARS].add_prefix("c_")], axis=1).assign(tramo=tramo, cik=x.reset_index(drop=True).cik.values))
F = pd.concat(F)
F.to_parquet(D / "temas.parquet")
print(F.groupby("tramo").agg(n=("cik", "size"), a=("date", "min"), b=("date", "max")), F.duplicated(["cik", "date"]).sum())
