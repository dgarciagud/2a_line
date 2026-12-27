"""p61: p32 bruto y neto en las mismas fechas que los fondos, para comparar igual con igual."""
import numpy as np
import pandas as pd
import p32_multitema as p32
import p32_referencia_v2 as ref
from p60_factores_recientes import ff
sh = lambda x: round(x.mean() / x.std() * 12 ** .5, 2)
H = []
for tr, x, A, PX, sector, fechas in ref.segmentos()[1:]:
    q, T = p32.puntua(x)
    sec = np.array([sector.get(t, "Other") for t in A.columns], dtype=object)
    sec = np.where(pd.isna(sec), "Other", sec).astype(str)
    H.append(p32.simula(A, PX, sec, q[["ticker", "date", "composite", "beta"]].dropna(subset=["composite"]), 6))
h = pd.concat(H)
r = pd.read_csv(p32.RES / "p53_series.csv", index_col=0).TODOS_reparado
r.index = pd.PeriodIndex(r.index, freq="M")
print("control con la serie guardada, corr", round(h.neto.corr(r), 4))
mk = ff("F-F_Research_Data_5_Factors_2x3")["Mkt-RF"]
for a, b in (("2019-07", "2020-12"), ("2021", "2026-09"), ("2019-07", "2026-09")):
    z = h[a:b]
    be = z.bruto.cov(mk.reindex(z.index)) / mk.reindex(z.index).var()
    print(a, b, "bruto", sh(z.bruto), "sin beta", sh(z.bruto - be * mk.reindex(z.index)), "neto", sh(z.neto), "| % anual bruto", round(z.bruto.mean() * 1200, 2), "coste", round(z.coste.mean() * 1200, 2), "rotación anual", round(z.rotacion.mean() * 12, 2), "beta", round(be, 2), "nº", int(z.largos.mean() + z.cortos.mean()))
