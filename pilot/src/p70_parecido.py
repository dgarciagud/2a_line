"""p70 · parecido final con CPZ: cada característica y las PREDICCIONES de LightGBM (entrenado solo con CPZ hasta junio de 2014) con datos propios frente a CPZ, misma empresa y mes 2014-07..2016-12. Compara con las traducciones de p50. Sin rentabilidades de carteras."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import p50_mezcla as z, p70_carac as k
import lightgbm as lgb, numpy as np, pandas as pd
O, C26 = k.O, z.n.C26
en = pd.read_csv(O / "enlace_cpz.csv", index_col=0).iloc[:, 0]
p = pd.read_parquet(z.n.m.PANEL, columns=["permno", "date", "ret"] + C26)
p["mes"] = p.date.dt.to_period("M"); gr = lambda s, g: s.groupby(g).transform(z.p32.rank_gauss).fillna(0.)  # noqa: E731
v = pd.read_parquet(k.R / "data/processed/p67_volumen.parquet", columns=["date", "permno", "tam"])
t = p[p.date < "2012-01-01"].merge(v, on=["date", "permno"]); t = t[t.tam <= 1000]                       # población parecida a la de p69
X = pd.DataFrame({c: gr(t[c], t.mes) for c in C26}).values.astype("float32"); y = gr(t.ret, t.mes).values.astype("float32")
w = 1000 / t.groupby("mes").ret.transform("size").values
g = lgb.train(z.n.LGB | {"num_threads": 4}, lgb.Dataset(X, y, weight=w), z.n.ARBOLES)
P = p[p.date >= "2014-07-01"].drop(columns=["ret", "date"])
viejo = pd.read_parquet(O / "panel.parquet"); viejo = viejo[["ticker", "date"] + list(z.MAPA.values())].rename(columns={b: a for a, b in z.MAPA.items()})
R = {}
for nom, D in (("p50", viejo), ("p70", pd.read_parquet(O / "carac_lista.parquet")), ("p70 con DVC", None)):
    if D is None:
        continue
    D = D[(D.date < "2016-12-01") & D.ticker.isin(en.index)].assign(permno=lambda d: d.ticker.map(en), mes=lambda d: d.date.dt.to_period("M") + 1)
    c = D.merge(P, on=["permno", "mes"], suffixes=("", "_c"))
    a, b = (pd.DataFrame({x: gr(c[x + s], c.mes) for x in C26}).values for s in ("", "_c"))
    pr = pd.DataFrame({"mes": c.mes, "a": g.predict(a), "b": g.predict(b)})
    R[nom] = {x: np.nanmean([h[x].corr(h[x + "_c"], method="spearman") for _, h in c.groupby("mes")]) for x in C26} | {"PREDICCIÓN": np.mean([h.a.corr(h.b, method="spearman") for _, h in pr.groupby("mes")]), "cobertura": c[C26].notna().mean().mean()}
T = pd.DataFrame(R); T.to_csv(O / "parecido.csv"); print(T.round(2).T.to_string()); print("media de las 26", T.iloc[:26].mean().round(3).to_dict(), "filas", len(c))
L = pd.read_parquet(O / "carac_lista.parquet"); L = L[L.date >= "2020-06-01"]; print("cobertura 2020-2026", L[C26].notna().mean().round(2).to_dict())
