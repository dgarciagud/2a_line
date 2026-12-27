"""p70 · comprobaciones del panel: (1) igual que p53 donde coinciden; (2) cobertura; (3) las 26 características frente a CPZ, misma empresa y mes, 2014-07..2016-12; (4) parecido de las predicciones del modelo. No calcula rentabilidades de ninguna cartera."""
import json, pickle, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import p50_mezcla as z
import p32_referencia_v2 as ref
import numpy as np, pandas as pd
R = Path(__file__).resolve().parents[1]; O = R / "data/processed/p70"; MAPA = z.MAPA
x = pd.read_parquet(O / "panel.parquet"); A, PX, VOL, spy, sector, fechas = pickle.loads((O / "precios.pkl").read_bytes())
v = list(MAPA.values())
y = ref.segmentos()[2][1]
j = x.merge(y, on=["ticker", "date"], suffixes=("", "_v"))
print("filas comunes con p53", len(j), {c: round(float((np.isclose(j[c], j[c + "_v"], rtol=1e-6) | (j[c].isna() & j[c + "_v"].isna())).mean()), 3) for c in v})
U = pd.read_csv(R / "results/p65_universo_darwinex.csv"); ad = set(U[~U.en_panel_p32].ticker)
q = x[x.date >= "2020-06-01"]
print("cobertura 2020-26 S&P / adicionales"); print(pd.DataFrame({"sp": q[~q.ticker.isin(ad)][v].notna().mean(), "adic": q[q.ticker.isin(ad)][v].notna().mean()}).round(2).T.to_string())
print("acciones por fecha", q.groupby("date").size().iloc[::12].to_dict())
# enlace con CPZ por rentabilidad
p = pd.read_parquet(z.n.m.PANEL, filters=[("date", ">=", pd.Timestamp("2010-01-01"))])
P = p.assign(mes=p.date.dt.to_period("M")).pivot(index="mes", columns="permno", values="ret")
me = A.ffill(limit=3).groupby(A.index.to_period("M")).last().pct_change(fill_method=None).loc["2010-01":"2016-12"]
P = P.reindex(me.index); en = {}
for t in me:
    a = me[t]; k = a.notna()
    if k.sum() < 18: continue
    d = (P[k].sub(a[k], axis=0)).abs(); n = d.notna().sum(); d = d.median().where(n >= 12)
    if d.notna().any() and d.min() < .0015: en[t] = d.idxmin()
print("enlazadas con CPZ", len(en), "de", int((me.notna().sum() >= 18).sum()), "| repetidas", pd.Series(en).duplicated().sum(), "| adicionales", sum(t in ad for t in en))
f = x[(x.date < "2016-12-01") & x.ticker.isin(en)].copy(); f["permno"] = f.ticker.map(en); f["mes"] = f.date.dt.to_period("M") + 1
c = f.merge(p.assign(mes=p.date.dt.to_period("M")), on=["permno", "mes"], suffixes=("", "_c"))
rk = lambda s: s.groupby(c.mes).rank(pct=True)
C = pd.DataFrame({k: c.assign(a=rk(c[k]), b=rk(c[m])).groupby("mes").apply(lambda g: g.a.corr(g.b)) for k, m in MAPA.items()}).mean().sort_values()
print("filas", len(c), "\n", C.round(2).to_dict(), "media", round(C.mean(), 3))
C.to_csv(O / "equivalencia.csv"); pd.Series(en).to_csv(O / "enlace_cpz.csv")
c[["ticker", "date", "permno", "mes"]].to_parquet(O / "comunes.parquet")
# ¿qué otra variable del panel mide mejor las peores?
nc = [k for k in x.columns if k not in ("ticker", "date", "cik", "sector")]
for k in C[C < .75].index:
    s = {m: np.nanmean([g[m].corr(g[k], method="spearman") for _, g in c.groupby("mes")]) for m in [m if m in c else m for m in nc if m in c]}
    print(k, "mejores candidatas", {a: round(b, 2) for a, b in sorted(s.items(), key=lambda t: -abs(t[1]))[:4]})
