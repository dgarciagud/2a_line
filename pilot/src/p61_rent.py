"""p61: posiciones y rentabilidad mensual declarada (N-PORT) de todo el censo, y su Sharpe por periodo."""
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import p60_lee as L
from p60_factores_recientes import ff, met
from p61_baja import A as GA, N
D = L.R / "raw/p61"
P = L.R / "processed/p61"


def uno(f):
    p, r = L.uno(f)
    s = f.name.split("_")[0]
    return [dict(d, fondo=s, publicado=f.name.split("_")[1]) for d in p], [dict(d, fondo=s) for d in r]


def series():
    r = pd.read_parquet(P / "rent.parquet")
    m = pd.to_datetime(r.corte).dt.to_period("M")
    x = pd.concat([pd.DataFrame(dict(fondo=r.fondo, clase=r.clase, m=m - (3 - i), r=pd.to_numeric(r[f"r{i}"], errors="coerce"), nav=r.nav)) for i in (1, 2, 3)]).dropna(subset="r")
    x["m"] = x.m.astype("period[M]")
    n = x.groupby(["fondo", "clase"]).r.size().reset_index().sort_values("r").drop_duplicates("fondo", keep="last")
    x = x.merge(n[["fondo", "clase"]])
    return x.drop_duplicates(["fondo", "m"], keep="last").pivot(index="m", columns="fondo", values="r") / 100, r.sort_values("corte").groupby("fondo").nav.median() / 1e6


if __name__ == "__main__":
    P.mkdir(exist_ok=True)
    if not (P / "rent.parquet").exists():
        with ProcessPoolExecutor() as p:
            X = list(p.map(uno, sorted((D / "nport").glob("*.xml")), chunksize=4))
        pd.DataFrame([d for x in X for d in x[0]]).to_parquet(P / "posiciones.parquet")
        pd.DataFrame([d for x in X for d in x[1]]).to_parquet(P / "rent.parquet")
    S, nav = series()
    F = ff("F-F_Research_Data_5_Factors_2x3")
    y = json.load(open(L.R / "raw/p60/y_VMNFX.json"))["chart"]["result"][0]
    y = pd.Series(y["indicators"]["adjclose"][0]["adjclose"], index=pd.to_datetime(y["timestamp"], unit="s").to_period("M"))
    y = y[~y.index.duplicated()].pct_change()
    v = S["S000019457"].dropna()
    print("control VMNFX contra Yahoo: corr", round(v.corr(y.reindex(v.index)), 4), "dif máx", round((v - y.reindex(v.index)).abs().max(), 4), v.index[0], v.index[-1])
    E = S.sub(F.RF.reindex(S.index), axis=0)
    mk = F["Mkt-RF"].reindex(S.index)
    M = F[["Mkt-RF", "SMB", "HML", "RMW", "CMA"]].assign(MOM=ff("F-F_Momentum_Factor").iloc[:, 0]).reindex(S.index)
    o = []
    for s in E:
        e = E[s].dropna()
        X = np.column_stack([np.ones(len(e)), M.loc[e.index]])
        b = np.linalg.lstsq(X, e, rcond=None)[0] if len(e) > 24 else [np.nan] * 7
        be = e.cov(mk[e.index]) / mk[e.index].var()
        o.append(dict(fondo=N[s], grupo="A" if s in GA else "B", desde=e.index[0], hasta=e.index[-1], n=len(e), nav=round(nav[s]), beta=be, vol=e.std() * 12 ** .5 * 100, anual=e.mean() * 1200, SR=met(e), SR_2020=met(e[:"2020-12"]) if len(e[:"2020-12"]) > 9 else np.nan, SR_21_23=met(e["2021":"2023-06"]), SR_23_26=met(e["2023-07":]), SR_2021=met(e["2021":]), SR_sinbeta_21=met((e - be * mk[e.index])["2021":]), alfa=b[0] * 1200, HML=b[3], RMW=b[4], CMA=b[5], MOM=b[6]))
    T = pd.DataFrame(o).sort_values(["grupo", "SR_2021"], ascending=[True, False])
    print(T.round(2).to_string(index=False))
    T.to_csv(L.R.parent / "results/p61_fondos.csv", index=False)
    E.rename(columns=N).to_csv(L.R.parent / "results/p61_series_exceso.csv")
