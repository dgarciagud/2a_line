"""p61: índice a igual peso de los fondos del grupo A, incluidos los cerrados, y Sharpe por tramo con ventanas cortas."""
import numpy as np
import pandas as pd
from p61_baja import A, N
from p60_factores_recientes import R
E = pd.read_csv(R.parents[1] / "results/p61_series_exceso.csv", index_col=0)
E.index = pd.PeriodIndex(E.index, freq="M")
sh = lambda x: round(x.mean() / x.std() * 12 ** .5, 2) if len(x.dropna()) >= 12 else np.nan
g = E[[N[s] for s in A if N[s] in E]]
g = g.drop(columns=[c for c in g if c.startswith("AGF")])
i = g.mean(axis=1)[:"2026-09"]
for a, b in (("2019-07", "2020-12"), ("2021", "2026-09"), ("2019-07", "2026-09")):
    print("índice neutral, incluye cerrados", a, b, "Sharpe", sh(i[a:b]), "% anual", round(i[a:b].mean() * 1200, 1), "fondos vivos", int(g[a:b].notna().sum(axis=1).median()))
print("Sharpe 2019-07/2020-12:", {c: sh(E.loc[:"2020-12", c]) for c in E if E.loc[:"2020-12", c].notna().sum() >= 12})
p = pd.read_csv(R.parents[1] / "results/p53_series.csv", index_col=0)
p.index = pd.PeriodIndex(p.index, freq="M")
p = p.TODOS_reparado
c = E.loc["2021":].copy()
c["p32"] = p
k = [x for x in c if c[x].notna().sum() >= 40]
print(c[k].corr().round(2).to_string())
