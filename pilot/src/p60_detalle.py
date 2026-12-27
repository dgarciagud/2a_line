"""p60, detalle: comprobación de enlaces, tamaño, lista Darwinex, descomposición dentro del panel, copia con retraso, rotación y regresión."""
import json
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
import p60_atribucion as B
from p60_factores_recientes import ff
R, D, TEM, sh = B.R, B.D, B.TEM, B.sh


def dolvol(ts):
    def u(t):
        try:
            r = json.loads((R / f"data/raw/p60/yahoo/{t}.json").read_text())["chart"]["result"][0]
            q = r["indicators"]["quote"][0]
            s = pd.Series(np.array(q["close"], float) * np.array(q["volume"], float), pd.to_datetime(r["timestamp"], unit="s").to_period("Q"))
            return t, s.groupby(level=0).median()
        except Exception:
            return t, None
    with ThreadPoolExecutor(8) as p:
        return pd.DataFrame({t: s for t, s in p.map(u, ts) if s is not None})


if __name__ == "__main__":
    S, E, Rr, C, W, sin = B.analiza("VMNFX")
    q = pd.concat([x[3].assign(m=x[0]) for x in W])
    print("dentro por año", q.assign(a=q.m.dt.year).groupby("a").apply(lambda g: round(g[g.dentro].w.abs().sum() / g.w.abs().sum(), 2)).to_dict())
    u = q[q.m == q.m.max()].copy()
    u["abs"] = u.w.abs()
    print("fuera, mayores hoy:", u[~u.dentro].sort_values("abs", ascending=False)[["nombre", "tk", "w"]].head(14).round(4).values.tolist())
    # ¿nombres del S&P 500 marcados como fuera?
    pan = pd.read_parquet(D / "temas.parquet", columns=["ticker", "date", "cik"])
    ult = set(pan[pan.date == pan.date.max()].ticker)
    print("ticker en panel pero 'fuera' (fallo de enlace):", u[~u.dentro & u.tk.isin(ult)].tk.tolist(), "sin cik:", round(q[q.cik.isna()].w.abs().sum() / q.w.abs().sum(), 3))
    V = dolvol(sorted(q.tk.dropna().unique()))
    q["dv"] = [V.at[m.asfreq("Q"), t] if t in V and m.asfreq("Q") in V.index else np.nan for m, t in zip(q.m, q.tk)]
    print("volumen diario mediano M$: dentro", round(q[q.dentro].dv.median() / 1e6, 1), "fuera", round(q[~q.dentro].dv.median() / 1e6, 1), "p10 fuera", round(q[~q.dentro].dv.quantile(.1) / 1e6, 1))
    X = pd.concat([x[2] for x in W])
    P = X.mul(q.w.reindex(X.index), axis=0)
    def serie(m):
        return P[m.reindex(P.index).values].sum()
    dz = set(pd.read_json(R / "data/processed/p60/dz.json", typ="series"))
    q["dz"] = q.tk.isin(dz)
    print("en lista Darwinex, % bruto:", q.assign(a=q.m.dt.year).groupby("a").apply(lambda g: round(g[g.dz].w.abs().sum() / g.w.abs().sum(), 2)).to_dict())
    G = {"todo": q.w != 0, "dentro panel": q.dentro, "fuera panel": ~q.dentro, "lista Darwinex": q.dz, "fuera, volumen alto": ~q.dentro & (q.dv > q[~q.dentro].dv.median()), "fuera, volumen bajo": ~q.dentro & (q.dv <= q[~q.dentro].dv.median())}
    F = ff("F-F_Research_Data_5_Factors_2x3")
    mk = F["Mkt-RF"]
    for k, m in G.items():
        s = serie(m)
        br = q[m].groupby("m").w.apply(lambda v: v.abs().sum()).mean()
        b = s.cov(mk.reindex(s.index)) / mk.reindex(s.index).var()
        print(f"  {k:22s} bruto {br:.2f} | % anual por 100 de bruto {s.mean()*1200/br:5.2f} | Sharpe {sh(s):5.2f} | sin beta {sh(s-b*mk.reindex(s.index)):5.2f} | 2019-20 {sh(s[:'2020-12']) if len(s[:'2020-12'])>12 else np.nan} | 2021+ {sh(s['2021':])}")
    # descomposición dentro del panel
    H = []
    for c, t, XX, g in W:
        r = XX[g.dentro.values].groupby(g[g.dentro].cik).mean()
        H.append(c)
    # todas las acciones del panel necesitan rentabilidad propia: precios del panel
    import p32_referencia_v2 as ref
    A = {}
    for tr, x, a, px, sec, fe in ref.segmentos()[1:]:
        lv = a.ffill().groupby(a.index.to_period("M")).last()
        A[tr] = lv
    par = pd.read_parquet(D / "temas.parquet", columns=["ticker", "date", "cik", "tramo"])
    par["mes"] = par.date.dt.to_period("M")
    O = []
    for c, t, XX, g in W:
        z = par[par.mes == g.corte.dt.to_period("M").iloc[0]].drop_duplicates("cik").set_index("cik")
        a = A[z.tramo.iloc[0]]
        ms = [m for m in list(XX.columns)]
        if ms[-1] not in a.index:                      # el corte 2021-09 cruza de tramo: se usan los meses disponibles
            ms = [m for m in ms if m in a.index]
        for m in ms:
            r = (a.loc[m] / a.loc[m - 1] - 1).reindex(z.ticker.reindex(t.index)).fillna(0).values
            O.append(dict(m=m, total=t.w @ r, entre=t.entre @ r, intra=t.intra @ r, senal=t.senal @ r, resto=(t.intra - t.senal) @ r))
    O = pd.DataFrame(O).set_index("m")
    O.to_csv(R / "results/p60_VMNFX_descomp_dentro.csv")
    print("dentro del panel:", {k: (round(O[k].mean() * 1200, 2), sh(O[k])) for k in O}, "meses", len(O), "| corr con réplica dentro", round(O.total.corr(S.dentro), 3))
    # rotación entre trimestres
    ro = []
    for (c0, *_a, g0), (c1, *_b, g1) in zip(W[:-1], W[1:]):
        a, b = g0.groupby("cusip").w.sum(), g1.groupby("cusip").w.sum()
        ro.append(a.sub(b, fill_value=0).abs().sum() / (a.abs().sum() + b.abs().sum()))
    print("rotación trimestral neta, una dirección:", round(np.mean(ro), 2))
    # copia con retraso
    S2, *_ = B.analiza("VMNFX", "publicado")
    for k in ("replica", "dentro", "fuera"):
        print("copia tras publicarse", k, sh(S2[k]), "2021+", sh(S2.loc["2021":, k]), "% anual por 100 bruto", round(S2[k].mean() * 1200 / (1.94 * (1 if k == "replica" else .19 if k == "dentro" else .81)), 2))
    # regresión larga del fondo
    import statsmodels.api as sm
    r = json.load(open(R / "data/raw/p60/y_VMNFX.json"))["chart"]["result"][0]
    y = pd.Series(r["indicators"]["adjclose"][0]["adjclose"], index=pd.to_datetime(r["timestamp"], unit="s").to_period("M"))
    y = y[~y.index.duplicated()].pct_change()[:"2026-10"] - F.RF
    M = F[["Mkt-RF", "SMB", "HML", "RMW", "CMA"]].assign(MOM=ff("F-F_Momentum_Factor").iloc[:, 0])
    p = pd.read_csv(R / "results/p53_series.csv", index_col=0).TODOS_reparado
    p.index = pd.PeriodIndex(p.index, freq="M")
    for n, Xr in (("FF5+MOM", M), ("p32", p.to_frame("p32")), ("FF5+MOM 2021+", M["2021":])):
        d = pd.concat([y.rename("y"), Xr], axis=1).dropna()
        f = sm.OLS(d.y, sm.add_constant(d.iloc[:, 1:])).fit(cov_type="HAC", cov_kwds={"maxlags": 6})
        print(n, len(d), "alfa % anual", round(f.params.iloc[0] * 1200, 2), "t", round(f.tvalues.iloc[0], 2), "R2", round(f.rsquared, 2), f.params.iloc[1:].round(2).to_dict())
    pp = p["2019-10":"2026-09"]
    print("p32 mismas fechas", sh(pp), "corr con dentro", round(pp.corr(S.dentro), 2), "con réplica", round(pp.corr(S.replica), 2), "con descomp intra", round(pp.corr(O.intra), 2))
