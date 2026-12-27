"""p60: qué señales usa el fondo y de dónde sale su resultado. Descriptivo, según results/p60_config.json."""
import json
import sys
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")
R = Path(__file__).resolve().parents[1]
D = R / "data/processed/p60"
TEM = ["Value", "Profitability", "Quality", "Profit Growth", "Momentum", "Investment", "Debt Issuance", "Accruals", "Low Leverage", "Low Risk", "Seasonality", "Short-Term Reversal", "Size"]


def sh(x):
    x = pd.Series(x).dropna()
    return round(float(x.mean() / x.std() * 12 ** .5), 2)


def mapa():
    m = {}
    for v in json.loads((R / "data/raw/edgar/company_tickers.json").read_text()).values():
        m[v["ticker"]] = v["cik_str"]
    for f, a, b in (("p30_enlaces.csv", "t", "cik"), ("p4_enlaces_secid_cik.csv", "symbol", "cik"), ("p17_mapeo_tickers.csv", "ticker", "cik")):
        d = pd.read_csv(R / "results" / f).dropna(subset=[a, b])
        m.update(dict(zip(d[a].astype(str), d[b].astype(int))))
    n = lambda t: t.replace("-", "").replace(".", "")
    return {**{n(k): v for k, v in m.items()}, **m}


def precios_mes():
    """Nivel a fin de mes por CUSIP: Yahoo ajustado si el enlace es válido; si no, precio oficial SEC."""
    A = pd.read_parquet(D / "adj.parquet")
    Am = A.ffill().groupby(A.index.to_period("M")).last()
    vivo = A.notna().groupby(A.index.to_period("M")).sum()
    f = pd.read_parquet(D / "ftd.parquet").sort_values("fecha")
    f = f[f.precio > 0]
    Fm = f.assign(m=(f.fecha - pd.Timedelta(days=1)).dt.to_period("M")).groupby(["m", "cusip"]).precio.last().unstack()
    Fm = Fm.reindex(Am.index)
    ult = Fm.apply(lambda s: s.last_valid_index())
    return Am, Fm.ffill(), ult


def cartera(fondo, inicio="corte"):
    e = pd.read_parquet(D / "enlazadas_ok.parquet")
    e = e[e.fondo == fondo].copy()
    m = mapa()
    e["cik"] = e.tk.map(m).fillna(e.tk.str.replace("[-./]", "", regex=True).map(m))
    e["m"] = (e.corte if inicio == "corte" else pd.to_datetime(e.publicado)).dt.to_period("M")
    Am, Fm, ult = precios_mes()
    cortes = sorted(e.m.unique())
    T = pd.read_parquet(D / "temas.parquet")
    T["mes"] = T.date.dt.to_period("M")
    T["c"] = T.corte if "corte" in T else T.mes
    fil, sin = [], []
    for k, c in enumerate(cortes[:-1] if inicio == "corte" else cortes):
        fin = cortes[k + 1] if k + 1 < len(cortes) else Am.index[-1]
        g = e[e.m == c]
        ms = [x for x in Am.index if c <= x <= fin]
        if len(ms) < 2:
            continue
        cab = g.corte.dt.to_period("M").iloc[0]
        tem = T[T.mes == cab].sort_values("mktcap", ascending=False).drop_duplicates("cik").set_index("cik")
        P = {}
        for i, x in g.iterrows():
            v = Am.loc[ms, x.tk].values if x.ok and x.tk in Am else Fm.loc[ms, x.cusip].values if x.cusip in Fm and ult[x.cusip] >= c else None
            if v is not None and np.isfinite(v[0]):
                v = pd.Series(v).ffill().values / v[0]
                sal = v[1:] / v[:-1]
                if (sal > 4).any() or (sal < .12).any():      # split sin ajustar o dato roto
                    v = None
            else:
                v = None
            if v is None:
                sin.append((c, x.nombre, x.pct))
                continue
            P[i] = np.diff(v)
        X = pd.DataFrame(P, index=ms[1:]).T
        q = g.loc[X.index]
        fil.append((c, q.assign(w=q.pct / 100, dentro=q.cik.isin(tem.index)), X, tem, g))
    return fil, sin


def analiza(fondo, inicio="corte"):
    fil, sin = cartera(fondo, inicio)
    S, E, Rr, COB, W = [], [], [], [], []
    for c, q, X, tem, g in fil:
        w = q.w.values[:, None]
        pl = X.values * w
        d = q.dentro.values
        s = pd.DataFrame({"replica": pl.sum(0), "dentro": pl[d].sum(0), "fuera": pl[~d].sum(0), "largos": pl[q.w.values > 0].sum(0), "cortos": pl[q.w.values < 0].sum(0)}, index=X.columns)
        # dentro del panel: pesos sobre todas las acciones del panel
        W0 = q[d].groupby("cik").w.sum()
        t = tem.copy()
        t["w"] = W0.reindex(t.index).fillna(0.)
        r = (X[d].groupby(q[d].cik).mean()).reindex(t.index)
        sec = pd.get_dummies(t.sector.fillna("Other")).astype(float)
        ws = sec.T.dot(t.w) / sec.sum()
        t["entre"] = sec.dot(ws)                                   # reparto igual del neto sectorial
        t["intra"] = t.w - t.entre
        Z = t[TEM].fillna(0.)
        Z = Z - sec.dot((sec.T.dot(Z)).div(sec.sum(), axis=0))
        b, *_ = np.linalg.lstsq(Z.values, t.intra.values, rcond=None)
        t["senal"] = Z.values @ b
        rr = 1 - ((t.intra - t.senal) ** 2).sum() / (t.intra ** 2).sum()
        n, p = Z.shape
        Rr.append(dict(m=c, R2=rr, R2aj=1 - (1 - rr) * (n - 1) / (n - p - sec.shape[1]), corr_composite=t.intra.corr(t.composite)))
        z = t[TEM].fillna(0.)
        E.append(pd.concat([pd.Series(t.intra.values @ Z.values / t.intra.abs().sum(), TEM), pd.Series(b * 1e4, [f"b_{x}" for x in TEM])]).rename(c))
        COB.append(dict(m=c, n=len(g), bruto=g.pct.abs().sum() / 100, con_precio=q.w.abs().sum() / (g.pct.abs().sum() / 100), dentro=q[q.dentro].w.abs().sum() / q.w.abs().sum(), neto_dentro=q[q.dentro].w.sum(), neto_fuera=q[~q.dentro].w.sum(), concentracion_sector=ws.mul(sec.sum()).abs().max()))
        S.append(s)
        W.append((c, t, X, q))
    return pd.concat(S), pd.DataFrame(E), pd.DataFrame(Rr).set_index("m"), pd.DataFrame(COB).set_index("m"), W, sin


if __name__ == "__main__":
    Yf = {}
    for k in ("VMNFX", "QMNIX"):
        r = json.load(open(R / f"data/raw/p60/y_{k}.json"))["chart"]["result"][0]
        s = pd.Series(r["indicators"]["adjclose"][0]["adjclose"], index=pd.to_datetime(r["timestamp"], unit="s").to_period("M"))
        Yf[k] = s[~s.index.duplicated()].pct_change()
    for fondo in ("VMNFX", "QMNIX"):
        S, E, Rr, C, W, sin = analiza(fondo)
        if fondo == "QMNIX":
            print(C.round(2).to_string())
        print("=====", fondo, S.index[0], S.index[-1], len(S))
        print("cobertura", C.mean().round(3).to_dict())
        sin = pd.DataFrame(sin, columns=["m", "n", "p"])
        print("peso sin precio por trimestre (media, pp)", round(sin.p.abs().sum() / len(C), 1))
        S["fondo"] = Yf[fondo].reindex(S.index)
        print("corr réplica-fondo", round(S.replica.corr(S.fondo), 3), "| suma anual %:\n", (S.groupby(S.index.year).sum() * 100).round(1).to_string())
        print("Sharpe", {c: sh(S[c]) for c in S}, "| 2021+", {c: sh(S.loc["2021":, c]) for c in S})
        print("R2 de los 13 temas", Rr.mean().round(3).to_dict())
        ex = pd.DataFrame({"exposición": E[TEM].mean(), "t": E[TEM].mean() / E[TEM].std() * len(E) ** .5, "coef": E[[f"b_{x}" for x in TEM]].mean().values, "t_coef": (E[[f"b_{x}" for x in TEM]].mean() / E[[f"b_{x}" for x in TEM]].std() * len(E) ** .5).values, "% trim >0": (E[TEM] > 0).mean() * 100})
        print(ex.sort_values("exposición", ascending=False).round(2).to_string())
        S.to_csv(R / f"results/p60_{fondo}_series.csv"), E.to_csv(R / f"results/p60_{fondo}_exposicion.csv")
