"""p60: precios diarios ajustados y sin ajustar; valida cada enlace comparando el precio implícito del N-PORT con el de Yahoo en la fecha de corte."""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
D = Path(__file__).resolve().parents[1] / "data/processed/p60"
Y = D.parents[1] / "raw/p60/yahoo"


def lee(f):
    try:
        r = json.loads(f.read_text())["chart"]["result"][0]
        i = pd.to_datetime(r["timestamp"], unit="s").normalize()
        q = r["indicators"]
        c, a = pd.Series(q["quote"][0]["close"], i, dtype=float), pd.Series(q["adjclose"][0]["adjclose"], i, dtype=float)
        k = pd.Series(1., i)
        for s in (r.get("events", {}).get("splits") or {}).values():
            k[i < pd.Timestamp(s["date"], unit="s").normalize()] *= s["numerator"] / s["denominator"]
        ok = ~i.duplicated(keep="last")
        return f.stem, a[ok], (c * k)[ok]
    except Exception:
        return f.stem, None, None


if __name__ == "__main__":
    with ProcessPoolExecutor() as p:
        X = [x for x in p.map(lee, sorted(Y.glob("*.json")), chunksize=50)]
    A = pd.DataFrame({t: a for t, a, c in X if a is not None}).sort_index()
    C = pd.DataFrame({t: c for t, a, c in X if a is not None}).sort_index()
    ref = A.SPY.dropna().index if "SPY" in A else A.index[A.notna().sum(axis=1) > 500]
    A, C = A.reindex(ref), C.reindex(ref)
    A.to_parquet(D / "adj.parquet"), C.to_parquet(D / "raw.parquet")
    e = pd.read_parquet(D / "enlazadas.parquet")
    e["corte"] = pd.to_datetime(e.corte)
    cc = C.ffill(limit=5)
    fila = {d: cc.index[cc.index <= d][-1] for d in e.corte.unique()}
    e["yahoo"] = [cc.at[fila[d], t] if t in cc else np.nan for d, t in zip(e.corte, e.tk)]
    e["ratio"] = e.yahoo / e.precio
    e["ok"] = (e.ratio - 1).abs() < .03
    e.to_parquet(D / "enlazadas_ok.parquet")
    w = e.assign(w=e.pct.abs())
    print(len(X), A.shape)
    for f, g in w.groupby("fondo"):
        print(f, "| ok", round(g[g.ok].w.sum() / g.w.sum(), 3), "sin precio", round(g[g.yahoo.isna()].w.sum() / g.w.sum(), 3), "ratio malo", round(g[g.yahoo.notna() & ~g.ok].w.sum() / g.w.sum(), 3))
        print("  ok por año", (g[g.ok].groupby(g.corte.dt.year).w.sum() / g.groupby(g.corte.dt.year).w.sum()).round(2).to_dict())
    b = w[w.yahoo.notna() & ~w.ok].sort_values("w", ascending=False)
    print(b[["fondo", "corte", "nombre", "tk", "pct", "precio", "yahoo", "ratio"]].head(12).to_string())
