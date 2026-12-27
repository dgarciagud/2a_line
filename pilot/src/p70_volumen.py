"""p70 (copia de p67_volumen.py hasta 2016): volumen en dólares de cada empresa de CPZ. Donde hay enlace con OSAP, su dato; donde no, lo que indican sus puestos de tamaño y rotación en ese mes (regresión mensual en las enlazadas). Sin rentabilidades."""
from pathlib import Path
import numpy as np, pandas as pd
from scipy.special import ndtri
R = Path(__file__).resolve().parents[1]; B = R.parent / "data/processed"
p = pd.read_parquet(B / "panel.parquet", columns=["date", "permno", "LME", "LTurnover"], filters=[("date", "<", pd.Timestamp("2017-01-01"))])
p["fid"] = p.permno.map(pd.read_parquet(B / "firm_links.parquet").set_index("permno").fid)
p["po"] = p.fid.map(pd.read_parquet(R / "data/processed/p56/enlace.parquet").set_index("fid").permno)
a = p.date.dt.to_period("M") - 1
p["yyyymm"] = a.dt.year * 100 + a.dt.month
o = pd.read_parquet(R / "data/raw/osap_firma/volumen.parquet", columns=["permno", "yyyymm", "DolVol"]).rename(columns={"permno": "po"})
p = p.merge(o, on=["po", "yyyymm"], how="left")
p["v"] = (-p.DolVol.astype(float)).replace([np.inf, -np.inf], np.nan)
def mes(g):
    n = len(g); x, y = (ndtri(np.clip(g[c].rank().fillna(n / 2).values / (n + 1), .001, .999)) for c in ("LME", "LTurnover"))
    X = np.column_stack([np.ones(n), x, y, x * x, y * y, x * y, x ** 3, y ** 3]); k = g.v.notna().values
    if k.sum() < 100: return pd.DataFrame({"est": np.nan, "r2": np.nan}, index=g.index)
    b = np.linalg.lstsq(X[k], g.v.values[k], rcond=None)[0]; e = g.v.values[k] - X[k] @ b
    return pd.DataFrame({"est": X @ b, "r2": 1 - e.var() / g.v.values[k].var()}, index=g.index)
p = p.join(pd.concat([mes(g) for _, g in p.groupby("date")]))
p["vol"] = p.v.fillna(p.est)
p["tam"] = p.groupby("date").LME.rank(method="first", ascending=False)
p["pv"] = p.groupby("date").vol.rank(method="first", ascending=False); p["pe"] = p.groupby("date").est.rank(method="first", ascending=False)
s = pd.read_parquet(B / "sectors.parquet", columns=["date", "permno", "ind49"]); p = p.merge(s, on=["date", "permno"], how="left")
p["inmo"] = p.ind49.eq("RlEst")
p[["date", "permno", "fid", "vol", "v", "tam", "pv", "inmo"]].to_parquet(R / "data/processed/p70/volumen.parquet")
if __name__ == "__main__":
    q = p[p.date >= "1967"]; t = pd.cut(q.date.dt.year, [1966, 1976, 1986, 2003, 2011])
    f = lambda d: pd.Series({"empresas/mes": len(d) / d.date.nunique(), "R2": d.r2.mean(), "dato OSAP en los 800": d[d.pv <= 800].v.notna().mean(), "800 por volumen y por estimación iguales": (d[d.pv <= 800].pe <= 800).mean(),
        "800 fuera de las 1000 por tamaño": (d[d.pv <= 800].tam > 1000).mean(), "800 fuera de las 500": (d[d.pv <= 800].tam > 500).mean(), "500 fuera de las 800": (d[d.tam <= 500].pv > 800).mean(), "inmo en 800": (d.inmo & (d.pv <= 800)).sum() / d.date.nunique(), "puesto tamaño mediano de las nuevas": d[(d.pv <= 800) & (d.tam > 500)].tam.median()})
    print(q.groupby(t, observed=True).apply(f).round(3).T.to_string())
