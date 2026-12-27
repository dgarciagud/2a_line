"""p61: tamaño, número, neto, y exposición a los 13 temas de p32 de cada fondo con acciones directas."""
import warnings
import numpy as np
import pandas as pd
import p60_atribucion as B
from p61_baja import N
warnings.filterwarnings("ignore")
D, TEM, R = B.D, B.TEM, B.R
a = pd.read_parquet(D.parent / "p61/posiciones.parquet", columns=["fondo", "corte", "nombre", "cusip", "pct", "valor", "saldo", "lado", "activo", "pais", "cesta", "deriv"])
der = a[a.activo.isin(["DE", "DFE"])].groupby("fondo").size()
e = a[a.activo.eq("EC") & ~a.cesta.astype(bool) & (a.pct != 0)].copy()
c = pd.read_parquet(D / "cusip.parquet").sort_values("ym").drop_duplicates("cusip", keep="last").set_index("cusip").ticker
m = B.mapa()
e["tk"] = e.cusip.map(c)
e["cik"] = e.tk.map(m).fillna(e.tk.str.replace("[-./]", "", regex=True).map(m))
e["m"] = pd.to_datetime(e.corte).dt.to_period("M")
T = pd.read_parquet(D / "temas.parquet")
T["mes"] = T.date.dt.to_period("M")
TT = {k: g.sort_values("mktcap", ascending=False).drop_duplicates("cik").set_index("cik") for k, g in T.groupby("mes")}
px = pd.read_parquet(D / "raw.parquet")
o, X = [], {}
for f, g in e.groupby("fondo"):
    r = []
    for k, q in g.groupby("m"):
        if k not in TT or q.pct.abs().sum() < 40:
            continue
        t = TT[k]
        d = q.cik.isin(t.index)
        w = q[d].groupby("cik").pct.sum().reindex(t.index).fillna(0) / 100
        sec = pd.get_dummies(t.sector.fillna("Other")).astype(float)
        ort = lambda y, M: y - M @ np.linalg.lstsq(M, y, rcond=None)[0]
        S = sec.values
        Z = np.column_stack([S, t[TEM].fillna(0)])
        i0, res = ort(w.values, S), ort(w.values, Z)
        nn = len(w)
        z = {x: ort(t[x].fillna(0).values, S) for x in TEM}
        us = q.pais.eq("US")
        r.append(dict(m=k, n=len(q), bruto=q.pct.abs().sum() / 100, corto=q[q.pct < 0].pct.abs().sum() / q.pct.abs().sum(), eeuu=q[us].pct.abs().sum() / q.pct.abs().sum(), dentro=q[d].pct.abs().sum() / q.pct.abs().sum(), n_dentro=int(d.sum()),
                      R2=1 - (res @ res) / (i0 @ i0) * (nn - S.shape[1]) / (nn - S.shape[1] - 13) if d.sum() > 25 else np.nan, **({x: i0 @ z[x] / np.abs(i0).sum() for x in TEM} if d.sum() > 25 else {})))
    if len(r) >= 2:
        r = pd.DataFrame(r).set_index("m")
        X[N[f]] = r
        o.append(dict(fondo=N[f], trim=len(r), deriv=int(der.get(f, 0) / len(r)), **r.mean().round(2)))
O = pd.DataFrame(o).set_index("fondo").sort_values("dentro")
print(O.iloc[:, :9].to_string())
print(O[[c for c in O if c in TEM]].dropna(how="all").to_string())
O.to_csv(R / "results/p61_posiciones.csv")
