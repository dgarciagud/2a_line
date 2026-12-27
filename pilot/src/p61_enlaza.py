"""p61: enlaza y valora las posiciones de los fondos con acciones directas de EE. UU. (misma tubería que p60). Pasos: yahoo | valida"""
import sys
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
import numpy as np
import pandas as pd
import p60_enlaza as E
import p60_precios as Q
D0, D = E.D, E.D.parent / "p61"
FS = {"S000072284": "MDT", "S000074384": "Steward", "S000013337": "Glenmede", "S000002614": "JPM", "S000070753": "AXS", "S000074838": "ConvLS"}


def yahoo():
    a = pd.read_parquet(D / "posiciones.parquet")
    a = a[a.fondo.isin(FS) & a.activo.eq("EC") & (a.pct != 0) & a.pais.eq("US")].copy()
    a["fondo"] = a.fondo.map(FS)
    c = pd.read_parquet(D0 / "cusip.parquet").sort_values("ym")
    u = c.drop_duplicates("cusip", keep="last").set_index("cusip").ticker
    ult = {}
    a["ym"] = pd.to_datetime(a.corte).dt.strftime("%Y%m")
    G = {k: g.drop_duplicates("cusip", keep="last").set_index("cusip").ticker for k, g in c.groupby("ym")}
    ks = sorted(G)
    def tk(cu, ym):
        for k in [k for k in ks if k <= ym][::-1][:2] + [k for k in ks if k > ym][:1]:
            if cu in G[k].index:
                return G[k][cu]
        return u.get(cu)
    a["tk"] = [tk(x, y) for x, y in zip(a.cusip, a.ym)]
    a["precio"] = a.valor.abs() / a.saldo.abs()
    a.to_parquet(D / "enlazadas.parquet")
    T = [t for t in sorted(a.tk.dropna().unique()) if not (E.Y / f"{t}.json").exists()]
    with ThreadPoolExecutor(12) as p:
        list(p.map(E.baja, T))
    print("sin ticker", round(a[a.tk.isna()].pct.abs().sum() / a.pct.abs().sum(), 3), "nuevos", len(T))


def valida():
    with ProcessPoolExecutor() as p:
        X = list(p.map(Q.lee, sorted(E.Y.glob("*.json")), chunksize=80))
    A = pd.DataFrame({t: a for t, a, c in X if a is not None}).sort_index()
    C = pd.DataFrame({t: c for t, a, c in X if a is not None}).sort_index()
    ref = A.index[A.notna().sum(axis=1) > 500]
    A, C = A.reindex(ref), C.reindex(ref)
    A.to_parquet(D / "adj.parquet"), C.to_parquet(D / "raw.parquet")
    e = pd.read_parquet(D / "enlazadas.parquet")
    e["corte"] = pd.to_datetime(e.corte)
    cc = C.ffill(limit=5)
    fila = {d: cc.index[cc.index <= d][-1] for d in e.corte.unique()}
    e["yahoo"] = [cc.at[fila[d], t] if t in cc else np.nan for d, t in zip(e.corte, e.tk)]
    e["ok"] = (e.yahoo / e.precio - 1).abs() < .03
    e.to_parquet(D / "enlazadas_ok.parquet")
    e["w"] = e.pct.abs()
    print((e[e.ok].groupby("fondo").w.sum() / e.groupby("fondo").w.sum()).round(3).to_dict())


if __name__ == "__main__":
    globals()[sys.argv[1]]()
