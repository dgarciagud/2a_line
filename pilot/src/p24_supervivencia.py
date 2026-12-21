"""Piloto · paso 24: sesgo de supervivencia en una cartera tipo v4 (Muse1), AlgoSeek 2018-2021.

Preregistro: results/p24_preregistro.json (escrito antes de ejecutar).
Reutiliza el código de Muse1 de la réplica (sin modificarlo): build_fundamentals.snapshot,
factores_v4.foto/de_precio y cartera_v4.normaliza/scores/objetivo/pesos.
Tres brazos con el mismo método: TODOS, COTIZAN_HOY y LISTA_DARWINEX.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
REP = Path("/home/user/replica_muse1/parte2/replica")
sys.path[:0] = [str(REP / "study_v4_2026-12-15" / "scripts"), str(REP / "study_v3_2026-12-15" / "scripts"), str(REP)]
import cartera_v4 as cv  # noqa: E402
import factores_v4 as fv  # noqa: E402
import v3  # noqa: E402
sys.path.insert(0, str(ROOT / "src"))
import p8_sectors as p8  # noqa: E402

bf = v3.bf
bf.CACHE = ROOT / "data" / "raw" / "edgar" / "companyfacts"
BARS = Path("/home/user/mlft/data/equities/market/sp500/daily_bars.parquet")
F14 = ["BM", "EP", "PayoutYield", "RoE", "IdioVolAHT", "Mom12m", "High52", "EarningsSurprise",
       "RevenueSurprise", "AssetGrowth", "ChTax", "Coskewness", "ReturnSkew", "Illiquidity"]
cv.ADM = F14                     # normaliza, scores y retornos_factores usan esta lista
SIGNO = {k: fv.SIGNO[k] for k in F14}


def precios():
    d = pd.read_parquet(BARS)
    d["date"] = pd.to_datetime(d.date)
    d["sec"] = d.sec_id.astype(str)
    piv = lambda c: d.pivot(index="date", columns="sec", values=c).sort_index()
    d["adj"] = d.close * d.adj_factor
    A, PX, VOL, VAF = piv("adj"), piv("close"), piv("volume"), piv("vol_adj_factor")
    spy = pd.read_parquet(REP / "study_v4_2026-12-15" / "data" / "adj_2005.parquet")["SPY"]
    spy = spy.reindex(A.index)
    assert spy.notna().all()
    return A, PX, VOL, VAF, spy


def chars_precio(A, PX, VOL, spy, fechas):
    r, sr = A.pct_change(fill_method=None), spy.pct_change(fill_method=None)
    vm = sr.rolling(252).var()
    beta = r.rolling(252).cov(sr).div(vm, axis=0)
    rv = np.sqrt((r.rolling(252).var() - beta ** 2 * vm.values[:, None]).clip(lower=0)) * np.sqrt(252)
    mx = A.rolling(252).max()
    out = []
    C = A.values
    for d in fechas:
        i = A.index.get_loc(d)
        rat = lambda a, b: C[i - a] / C[i - b] - 1 if i - b >= 0 else np.full(A.shape[1], np.nan)
        out.append(pd.DataFrame({"ticker": A.columns, "date": d, "Mom12m": rat(21, 273), "rev1m": rat(0, 21),
                                 "High52": C[i] / mx.values[i], "beta": beta.values[i], "IdioVolAHT": rv.values[i]}))
    x = pd.concat(out)
    y = fv.de_precio(A, PX, VOL, spy, fechas)[["ticker", "date", "Coskewness", "ReturnSkew", "Illiquidity"]]
    return x.merge(y, on=["ticker", "date"], how="left")


def acciones(cik, cut, sh):
    s = sh.get(cik)
    if s is None:
        return np.nan, None
    s = s[(s.filed <= cut) & ((cut - s.end).dt.days <= 400)]
    if s.empty:
        return np.nan, None
    s = s.sort_values(["end", "filed"])
    return float(s.shares.iloc[-1]), s.end.iloc[-1]


# sec_id con dos CIK (p4): el nuevo emisor sustituye al antiguo en la fecha de la operacion
CORTE_CIK = {(34899, 701221): (None, "2018-12-20"), (34899, 1739940): ("2018-12-20", None),       # Cigna
             (1510642, 1649338): (None, "2018-04-04"), (1510642, 1730168): ("2018-04-04", None)}  # Broadcom


def vale(sec, cik, d):
    a, b = CORTE_CIK.get((int(sec), int(cik)), (None, None))
    return (a is None or d > pd.Timestamp(a)) and (b is None or d <= pd.Timestamp(b))


def fundamentales(enl, fechas, PX, VAF):
    sh = {c: g for c, g in pd.read_parquet(ROOT / "data" / "processed" / "shares_pit.parquet").groupby("cik")}
    for g in sh.values():
        g["end"], g["filed"] = pd.to_datetime(g.end), pd.to_datetime(g.filed)
    filas = []
    first = VAF.apply(lambda s: s.first_valid_index())
    for cik, secs in enl.groupby("cik").sec.apply(list).items():
        F = bf.load_facts(int(cik))
        fo = {r["date"]: r for r in fv._uno((str(cik), int(cik), list(fechas)))} if F else {}
        for d in fechas:
            cut = d - pd.Timedelta(days=1)
            r = bf.snapshot(F, d.date()) if F else {}
            n, e = acciones(int(cik), cut, sh)
            f = fo.get(d, {})
            at1 = f.get("at1", np.nan)
            chtax = (f.get("txtq0", np.nan) - f.get("txtq1", np.nan)) / at1 if at1 and at1 > 0 else np.nan
            for s in secs:
                if s not in PX.columns or pd.isna(PX.at[d, s]) or not vale(s, cik, d):
                    continue
                v = VAF[s]
                e0 = max(e, first[s]) if e is not None else None
                ve = v.loc[:e0].dropna().iloc[-1] if e0 is not None and v.loc[:e0].notna().any() else v.dropna().iloc[0]
                mc = n * v.at[d] / ve * PX.at[d, s] if n == n else np.nan
                filas.append({"ticker": s, "date": d, "cik": int(cik), "mktcap": mc, **{k: r.get(k, np.nan) for k in
                              ("equity", "net_income_ttm", "dividends_ttm", "buybacks_ttm", "assets", "assets_1y", "sue", "rev_accel")},
                              "ChTax": chtax})
    x = pd.DataFrame(filas)
    m = x.mktcap.where(x.mktcap > 0)
    x["BM"] = x.equity / m
    x["EP"] = x.net_income_ttm.where(x.net_income_ttm > 0) / m
    x["PayoutYield"] = (x.dividends_ttm.fillna(0) + x.buybacks_ttm.fillna(0)) / m
    x["RoE"] = x.net_income_ttm / x.equity.where(x.equity > 0)
    x["EarningsSurprise"], x["RevenueSurprise"] = x.sue, x.rev_accel
    x["AssetGrowth"] = x.assets / x.assets_1y - 1
    x["log_mktcap"] = np.log(m)
    return x[["ticker", "date", "cik", "mktcap", "log_mktcap", "BM", "EP", "PayoutYield", "RoE",
              "EarningsSurprise", "RevenueSurprise", "AssetGrowth", "ChTax"]]


def pesos_por_anio(FR, fechas):
    P = json.loads((REP / "study_v4_2026-12-15" / "data" / "prior.json").read_text())
    orden = list(P["mu"])
    ix = [orden.index(c) for c in F14]
    m = np.array([P["mu"][c] for c in F14])
    R = np.array(P["R"])[np.ix_(ix, ix)]
    O = np.eye(len(m)) / P["sd"] ** 2
    W = {}
    for y in sorted({d.year + (d.month == 12) for d in fechas}):
        x = FR[FR.index <= pd.Timestamp(f"{y-1}-12-31")]
        mu = m
        if len(x) >= 12:
            s = (x.mean() / x.std() * 12 ** .5).fillna(0).values
            L = len(x) / 12 * np.linalg.inv(R)
            mu = np.linalg.solve(O + L, O @ m + L @ s)
        W[y] = pd.Series(cv.pesos(mu, R), F14)
    return pd.DataFrame(W).T


def simula(A, PX, sec, p):
    """cartera_v4.simula con el precio real de AlgoSeek (close) en lugar de Yahoo + splits."""
    tk = list(A.columns)
    C = A
    fechas = sorted(p.date.unique())
    g = dict(list(p.groupby("date")))
    pos = C.index.get_indexer(fechas) + 1
    V = C.ffill().values
    W = np.zeros(len(tk))
    H = []
    for k, d in enumerate(fechas):
        i = pos[k]
        j = pos[k + 1] if k + 1 < len(pos) else len(C) - 1
        if j <= i:
            break
        x = g[d].set_index("ticker").reindex(tk)
        s = x.composite.values.astype(float)
        act = np.isfinite(s) & np.isfinite(C.values[i - 1]) & np.isfinite(C.values[i])
        b = x.beta.values.astype(float).copy()
        for q in np.unique(sec):
            mm = sec == q
            ok = mm & act & np.isfinite(b)
            b[mm] = np.where(np.isfinite(b[mm]), b[mm], np.median(b[ok]) if ok.any() else 1.0)
        b = np.where(np.isfinite(b), b, 1.0)
        tgt = cv.objetivo(s, sec, b, act, W)
        sel = tgt != 0
        opera = sel & ((np.abs(tgt - W) > cv.BAND) | (k == 0))
        new = np.where(opera, tgt, W)
        new[~sel] = 0.
        new = v3.neutraliza(new, opera, sec, b)
        new = new / max(np.abs(new).sum(), 1.)
        dw = new - W
        bps = np.clip(.02 / PX.values[i] * 1e4 + 6, None, 40)
        bps = np.where(np.isfinite(bps), bps, 40)
        r = np.nan_to_num(V[j] / V[i] - 1)
        bruto, coste = float(new @ r), float(np.abs(dw) @ bps / 1e4)
        neto = bruto - coste
        H.append(dict(fecha=C.index[j], senal=d, bruto=bruto, coste=coste, neto=neto, rotacion=np.abs(dw).sum() / 2,
                      gross=np.abs(new).sum(), largos=int((new > 0).sum()), cortos=int((new < 0).sum()),
                      max_sector=max(abs(new[sec == q].sum()) for q in np.unique(sec)), beta=float(new @ b), activos=int(act.sum())))
        W = new * (1 + r) / (1 + neto)
    return pd.DataFrame(H).set_index("fecha")


def met(r):
    an, vo = r.mean() * 12, r.std(ddof=1) * 12 ** .5
    e = (1 + r).cumprod()
    return dict(ret_anual=an, vol_anual=vo, sharpe=an / vo, max_dd=float((e / e.cummax().clip(lower=1) - 1).min()), meses=len(r))


def main():
    A, PX, VOL, VAF, spy = precios()
    me = pd.Series(A.index, A.index).groupby(A.index.to_period("M")).max()
    fechas = [d for d in me.values if pd.Timestamp("2018-01-01") <= d <= pd.Timestamp("2021-11-30")]
    fechas = [pd.Timestamp(d) for d in fechas]
    enl = pd.read_csv(RES / "p4_enlaces_secid_cik.csv").dropna(subset=["cik"])
    enl["sec"] = enl.sec_id.astype(str)
    enl["cik"] = enl.cik.astype(int)
    pc = chars_precio(A, PX, VOL, spy, fechas)
    cache = ROOT / "data" / "processed" / "p24_fund.parquet"
    if cache.exists():
        fu = pd.read_parquet(cache)
    else:
        fu = fundamentales(enl, fechas, PX, VAF)
        fu.to_parquet(cache)
    assert not fu.duplicated(["ticker", "date"]).any()
    x = pc.merge(fu, on=["ticker", "date"], how="inner")
    x = x[[np.isfinite(A.at[d, s]) for s, d in zip(x.ticker, x.date)]]
    secmap = p8.sectors()
    secmap.index = secmap.index.astype(str)
    x["sector"] = x.ticker.map(secmap).fillna("Other")
    for k, s in SIGNO.items():
        x[k] = s * x[k]
    vivos = set(pd.read_csv(RES / "p17_mapeo_tickers.csv").dropna(subset=["ticker", "cik"]).cik.astype(int))
    dz = set(json.loads((REP / "study_2026-12-14" / "data" / "ticker_cik.json").read_text())["mapping"].values())
    brazos = {"TODOS": x, "COTIZAN_HOY": x[x.cik.isin(vivos)], "LISTA_DARWINEX": x[x.cik.isin(dz)]}
    sec = np.array([secmap.get(t, "Other") for t in A.columns])
    sec = np.where(pd.isna(sec), "Other", sec)
    R, series, cob = {}, {}, {}
    for nom, p in brazos.items():
        p = p.reset_index(drop=True)
        FR = cv.retornos_factores(p, A, spy)
        W = pesos_por_anio(FR, fechas)
        q = cv.scores(cv.normaliza(p), W)
        h = simula(A, PX, sec, q)
        series[nom] = h
        R[nom] = {"neto": met(h.neto), "bruto": met(h.bruto), "costes_anual": float(h.coste.mean() * 12),
                  "rotacion_mensual": float(h.rotacion.mean()), "gross_medio": float(h.gross.mean()),
                  "largos_cortos_min": [int(h.largos.min()), int(h.cortos.min())], "max_sector": float(h.max_sector.max()),
                  "beta_max": float(h.beta.abs().max()), "activos_medio": float(h.activos.mean()),
                  "pesos_2021": W.loc[2021].round(3).to_dict() if 2021 in W.index else None}
        cob[nom] = p.groupby("date").size().mean()
        print(nom, json.dumps(R[nom]["neto"]), flush=True)
    dif = {}
    for b in ("LISTA_DARWINEX", "COTIZAN_HOY"):
        d = (series["TODOS"].neto - series[b].neto).dropna()
        x0 = d.values - d.values.mean()
        n = len(x0)
        g = [x0[k:] @ x0[:n - k] / n for k in range(4)]
        v = g[0] + 2 * sum((1 - k / 4) * g[k] for k in range(1, 4))
        se = np.sqrt(v / n)
        dif[f"TODOS-{b}"] = {"media_anual": float(d.mean() * 12), "t_NW3": float(d.mean() / se),
                             "ic95_anual": [float((d.mean() - 1.96 * se) * 12), float((d.mean() + 1.96 * se) * 12)],
                             "corr": float(series["TODOS"].neto.corr(series[b].neto)),
                             "dif_sharpe": R["TODOS"]["neto"]["sharpe"] - R[b]["neto"]["sharpe"]}
    out = {"brazos": R, "diferencias": dif, "valores_medios_por_fecha": cob,
           "fechas": [str(fechas[0].date()), str(fechas[-1].date())]}
    (RES / "p24_resultado.json").write_text(json.dumps(out, indent=1, default=float, ensure_ascii=False))
    pd.DataFrame({k: v.neto for k, v in series.items()}).to_csv(RES / "p24_series_netas.csv")
    print(json.dumps(dif, indent=1))


if __name__ == "__main__":
    main()
