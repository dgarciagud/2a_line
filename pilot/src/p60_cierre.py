"""p60, comprobaciones finales: valores sin CIK, fondo antes de 2019, p32 por unidad de bruto, errores y sensibilidad de la parte no explicada."""
import json
import numpy as np
import pandas as pd
import p60_atribucion as B
from p60_factores_recientes import ff
R, D, TEM, sh = B.R, B.D, B.TEM, B.sh
S, E, Rr, C, W, sin = B.analiza("VMNFX")
q = pd.concat([x[3].assign(m=x[0]) for x in W])
V = pd.read_parquet(D / "raw.parquet")
n = q[q.cik.isna()].assign(a=lambda d: d.w.abs())
print("sin CIK, mayores:", n.groupby("nombre").a.agg(["sum", "size"]).sort_values("sum", ascending=False).head(14).round(3).to_dict("index"))
pan = pd.read_parquet(D / "temas.parquet", columns=["ticker", "date", "cik", "mktcap"])
print("empresas del panel por fecha", pan.groupby("date").cik.nunique().agg(["min", "median", "max"]).to_dict(), "| posiciones del fondo dentro, por trimestre", q[q.dentro].groupby("m").size().agg(["min", "median", "max"]).to_dict())
F = ff("F-F_Research_Data_5_Factors_2x3")
r = json.load(open(R / "data/raw/p60/y_VMNFX.json"))["chart"]["result"][0]
y = pd.Series(r["indicators"]["adjclose"][0]["adjclose"], index=pd.to_datetime(r["timestamp"], unit="s").to_period("M"))
y = (y[~y.index.duplicated()].pct_change() - F.RF).dropna()[:"2026-09"]
for a, b in (("2010", "2019-09"), ("2010", "2016"), ("2017", "2019-09"), ("2019-10", "2026-09"), ("2010", "2026")):
    z = y[a:b]
    print("fondo, exceso neto", a, b, "Sharpe", sh(z), "% anual", round(z.mean() * 1200, 2), "peor caída %", round(((1 + z).cumprod() / (1 + z).cumprod().cummax() - 1).min() * 100, 1))
print("réplica - fondo (exceso), % anual", round((S.replica - y.reindex(S.index)).mean() * 1200, 2))
p = pd.read_csv(R / "results/p53_series.csv", index_col=0)
p.index = pd.PeriodIndex(p.index, freq="M")
for k in ("TODOS_reparado", "LISTA_DARWINEX_reparado"):
    z = p.loc["2019-10":"2026-09", k]
    print("p32", k, "% anual por 100 bruto", round(z.mean() * 1200, 2), "Sharpe", sh(z), "vol", round(z.std() * 1200 ** .5 * 100 / 100 ** .5, 2))
O = pd.read_csv(R / "results/p60_VMNFX_descomp_dentro.csv", index_col=0)
br = C.dentro.mean() * C.bruto.mean()
for k in O:
    z = O[k]
    e = np.random.default_rng(0).choice(len(z) // 6, (4000, len(z) // 6))
    bl = z.values[:len(z) // 6 * 6].reshape(-1, 6)
    m = bl[e].reshape(4000, -1)
    s = m.mean(1) / m.std(1) * 12 ** .5
    print(k, "Sharpe", sh(z), "IC90", np.quantile(s, [.05, .95]).round(2), "| % anual por 100 de bruto dentro", round(z.mean() * 1200 / br, 2))
# la misma estructura con las señales de p32: ¿cuánto rinde el composite sobre las MISMAS acciones que tiene el fondo?
acierto = []
for c, t, X, g in W:
    d = g[g.dentro]
    h = X.loc[d.index].add(1).prod(axis=1) - 1
    comp = d.cik.map(t.composite)
    acierto.append(dict(m=c, ic_fondo=np.sign(d.w).corr(h, method="spearman"), ic_p32=comp.corr(h, method="spearman"), acuerdo=(np.sign(comp) == np.sign(d.w)).mean()))
a = pd.DataFrame(acierto).set_index("m")
print("trimestral, mismas acciones:", a.mean().round(3).to_dict(), "t", (a.mean() / a.std() * len(a) ** .5).round(2).to_dict())
