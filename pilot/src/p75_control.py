"""p75c: ¿lista de hoy o cambio real? Acierto dentro de grupo, dirección de tamaño y reversión, por años. Descriptivo."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
from scipy.stats import rankdata, norm
import p75_nombres as t
from p36_holdout import MEMB
x = pd.read_parquet(t.P / "p75/explica.parquet"); x = x[x.mes >= "2017-01"].copy(); Tn = {"2017-2020.06": ("2017-01", "2020-06"), "2020.07-2023.08": ("2020-07", "2023-08"), "2023.09-2026.11": ("2023-09", "2026-11")}
F = ["F_" + f for f in t.FAM]
for f, js in t.FAM.items(): x["F_" + f] = x[["S_" + j for j in js]].sum(axis=1)
m = pd.read_parquet(MEMB).dropna(subset=["ticker"]); K = set(zip(m.fecha.dt.to_period("M").astype(str), m.ticker)); ant = {k: str(pd.Period(k, "M") - 1) for k in x.mes.unique()}
x["sp"] = [a < "2020-07" or (ant[a], b) in K for a, b in zip(x.mes, x.tk)]
print("en el S&P 500 en ese momento", x.groupby("mes").sp.sum()[["2017-01", "2020-06", "2020-07", "2023-09", "2026-11"]].to_dict(), "empresas", x.groupby("mes").size()[["2020-07", "2023-09", "2026-11"]].to_dict())
def dentro(d):
    k = ["mes"]; g = d.groupby(k).y.transform(lambda y: norm.ppf((rankdata(y) - .5) / len(y))); g /= g.groupby(d.mes).transform("std"); g -= g.groupby(d.mes).transform("mean"); sd = d.groupby("mes").z.transform("std"); return pd.DataFrame({q: (((d[q] - d.groupby("mes")[q].transform("mean")) / sd) * g).groupby(d.mes).mean() for q in F + ["z"]}) * 100
R = {}
for n, d in (("S&P 500 de cada momento", x[x.sp]), ("fuera del S&P 500", x[~x.sp & (x.mes >= "2020-07")])):
    M = dentro(d)
    for k, (a, b) in Tn.items():
        q = M[a:b]
        if len(q): R[n[:12] + " " + k] = q.mean().round(2).astype(str) + " (" + (q.std() / len(q) ** .5).round(2).astype(str) + ")"
print(pd.DataFrame(R).to_string())
# dirección: rentabilidad mensual (cruda, frente a la media) de los quintiles de tamaño y de la reversión
y = x[x.mes >= "2020-07"].copy(); y["ex"] = (y.r - y.groupby("mes").r.transform("mean")) * 1200
for s in ("LME", "ST_REV", "r12_2", "Cash"):
    y["q"] = y.groupby("mes")["X_" + s].transform(lambda v: np.ceil(v.rank(pct=True, method="first") * 5)); y["tr"] = np.where(y.mes < "2023-09", "antes", "después"); print("==", s, "quintil 1 bajo .. 5 alto: exceso % anual y empuje medio del modelo\n", pd.concat([y.pivot_table(index="tr", columns="q", values="ex"), y.pivot_table(index="tr", columns="q", values="S_" + s)], axis=1).round(2).to_string())
    print("  Q5-Q1 por grupo:", {(a, "SP" if b else "fuera"): round(g[g.q == 5].ex.mean() - g[g.q == 1].ex.mean(), 1) for (a, b), g in y.groupby(["tr", "sp"])})
M = dentro(x); print("por año x100\n", M.groupby(M.index.str[:4]).mean().round(1).T.to_string())
# supervivencia directa: empresas que entraron tarde en el S&P o cotizan; exceso de las de la lista frente al mercado
i = {k: x[x.mes.between(*v)].groupby("mes").apply(lambda g: pd.Series({"fuera": g.r[~g.sp].mean(), "sp": g.r[g.sp].mean()})).mean() * 1200 for k, v in list(Tn.items())[1:]}; print("rentabilidad media anual, fuera y dentro del S&P:", {k: v.round(1).to_dict() for k, v in i.items()})
# operaciones: software / ciberseguridad
D = pd.read_parquet(t.P / "p75/operaciones.parquet"); u = pd.read_csv(t.R / "results/p65_universo_darwinex.csv").drop_duplicates("ticker").set_index("ticker"); D["sic"] = D.tk.map(u.sic); D["tr"] = np.where(D.mes < "2023-09", "antes", "después"); g = D.assign(act=D.tk.map(u.actividad)).groupby(["act", "tr"]).ex.sum().unstack().fillna(0) * 100; print(g.sort_values("después").iloc[[0, 1, 2, 3, 4, -4, -3, -2, -1]].round(2).to_string())
q = D[(D.sic == 7372)]; print("software 7372: % anual por lado", (q.groupby(["tr", "lado"]).ex.sum() / pd.Series({"antes": 38, "después": 39}) * 1200 if False else q.groupby(["tr", "lado"]).ex.sum() * 100).round(2).to_dict(), "tk", q[q.tr == "después"].groupby("tk").ex.sum().sort_values().mul(100).round(1).head(8).to_dict())
