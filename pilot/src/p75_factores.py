"""p75d: cada una de las 32 señales por separado, en las mismas empresas y meses. Descriptivo. IC (Spearman) con la rentabilidad neutral a mercado y beta, y quintil favorable - desfavorable (% anual, partes iguales, sin costes). Signo: el de la literatura, fijado aquí."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
from p75_nombres import FAM, P, R
N = [j for f in FAM.values() for j in f]; NEG = {"Investment", "DPI2A", "NOA", "OA", "AC", "Beta", "IdioVol", "Resid_Var", "ST_REV", "LME"}; sg = pd.Series({j: -1. if j in NEG else 1. for j in N})
x = pd.read_parquet(P / "p75/explica.parquet"); T = {"2004-16": ("2004-01", "2016-12"), "2017-20.06": ("2017-01", "2020-06"), "2020.07-23.08": ("2020-07", "2023-08"), "2023.09-26.11": ("2023-09", "2026-11")}
I, Q = {}, {}
for m, g in x.groupby("mes"):
    X = g[["X_" + j for j in N]].set_axis(N, axis=1) * sg; k = X.rank(pct=True); I[m] = k.corrwith(g.y.rank()); q = X.rank(pct=True); a, b = (q > .8), (q <= .2); r = g.r.values[:, None]; Q[m] = pd.Series(np.where(a.sum() > 0, (a * r).sum() / a.sum(), np.nan) - np.where(b.sum() > 0, (b * r).sum() / b.sum(), np.nan), N)
    for f, js in FAM.items(): c = X[js].mean(axis=1); q = c.rank(pct=True); Q[m]["= " + f] = g.r[q > .8].mean() - g.r[q <= .2].mean(); I[m]["= " + f] = q.corr(g.y.rank())
I, Q = pd.DataFrame(I).T.astype(float) * 100, pd.DataFrame(Q).T.astype(float) * 1200
def tab(M): z = M["2023-09":]; o = pd.DataFrame({k: M[a:b].mean() for k, (a, b) in T.items()}); o["t último"] = z.mean() / (z.std() / z.notna().sum() ** .5); return o  # noqa: E702
o = pd.concat([tab(I).add_prefix("IC "), tab(Q).add_prefix("Q ")], axis=1); S = pd.Series({"S": 0}); C = pd.DataFrame({j: x["S_" + j].abs().groupby(x.mes).mean() for j in N})["2020-07":].mean(); o["uso %"] = C / C.sum() * 100
o = o.loc[[i for f, js in FAM.items() for i in ["= " + f] + js]]; pd.set_option("display.width", 250); print(o.round(2).to_string()); o.to_csv(R / "results/p75_factores.csv")
