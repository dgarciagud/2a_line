"""Piloto · paso 40: señales de precio y negociación de OSAP (Chen y Zimmermann) construidas con nuestros datos.

Fuentes: WIKI completo (cierre ajustado desde 1962, para historia larga), los tres tramos del piloto (precio, volumen),
FF3 diario y mensual (Kenneth French), VIX diario (Yahoo, en lugar del VXO que dejó de publicarse en 2021),
fechas de anuncio de resultados de EDGAR (8-K con el apartado 2.02) y capitalización y SIC del panel.
Cada señal se calcula en la fecha de señal T (último día de negociación del mes) con datos hasta T, igual que p32.
Etapas: senales (construye y guarda; sin rentabilidades) | validacion (duplicados y correlación con OSAP).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
PROC = ROOT / "data" / "processed" / "p40"
PROC.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "src"))
import p24_supervivencia as p24  # noqa: E402
import p29_wiki_cobertura as p29  # noqa: E402
import p30_supervivencia as p30  # noqa: E402
import p31_diagnostico as p31  # noqa: E402
import p32_multitema as p32  # noqa: E402
import p36_holdout as p36  # noqa: E402
import p39_escalera as p39  # noqa: E402

INI_LARGO = pd.Timestamp("2001-01-01")
SUBD = ROOT / "data" / "raw" / "edgar" / "submissions"
SUBX = ROOT / "data" / "raw" / "edgar" / "submissions_extra"
TF_L = (3, 5, 10, 20, 50, 100, 200, 400, 600, 800, 1000)

# Señales de precio y negociación de OSAP que no se construyen, y por qué (las 8 primeras ya estaban fuera en p38)
EXCLUIDAS = {
    "Mom6mJunk": "calificaciones crediticias", "ProbInformedTrading": "datos intradía", "ShortInterest": "posiciones cortas",
    "retConglomerate": "segmentos de negocio", "MomSeason11YrPlus": "más de 11 años de precios por acción en el tramo 3",
    "MomSeason16YrPlus": "ídem", "MomOffSeason11YrPlus": "ídem", "MomOffSeason16YrPlus": "ídem",
    "BidAskSpread": "necesita máximos y mínimos diarios, que no tenemos",
    "zerotrade1M": "días sin negociación: siempre 0 en el S&P 500", "zerotrade6M": "ídem", "zerotrade12M": "ídem",
    "BetaLiquidityPS": "factor de liquidez de Pastor-Stambaugh no accesible", "FirmAgeMom": "edad de la empresa: casi no hay empresas jóvenes en el S&P 500 y no tenemos la fecha de alta en CRSP"}
# Señales OSAP que ya están en p32 con la misma definición (o casi): no se duplican
YA_EN_P32 = {"Mom12m": "ret_12_1", "Mom6m": "ret_6_1", "High52": "prc_highprc_252d", "IdioVolAHT": "ivol_252d",
             "Coskewness": "coskew", "ReturnSkew": "rskew_21d", "Illiquidity": "ami_126d", "STreversal": "ret_1_0",
             "MomSeason": "seas_2_5an", "Size": "market_equity", "DolVol": "dolvol_126d"}
NUEVAS = ["AnnouncementReturn", "BetaTailRisk", "betaVIX", "CoskewACX", "IdioVol3F", "IndMom", "IndRetBig", "IntMom",
          "LRreversal", "MaxRet", "Mom12mOffSeason", "MomOffSeason", "MomOffSeason06YrPlus", "MomRev", "MomSeason06YrPlus",
          "MomSeasonShort", "MomVol", "Price", "PriceDelayRsq", "PriceDelaySlope", "PriceDelayTstat", "RealizedVol",
          "ResidualMomentum", "ReturnSkew3F", "ShareVol", "std_turn", "TrendFactor", "VolSD", "VolMkt", "VolumeTrend",
          "Beta", "BetaFP", "MRreversal"]


# ---------------------------------------------------------------- utilidades
def ols(Y, X, minobs):
    """MCO columna a columna con huecos. Y n×K, X n×p sin huecos. Devuelve B (K×p), t (K×p), residuos (n×K), R2 (K)."""
    n, K = Y.shape
    p = X.shape[1]
    B, T = np.full((K, p), np.nan), np.full((K, p), np.nan)
    E, R2 = np.full((n, K), np.nan), np.full(K, np.nan)
    ok = np.isfinite(Y)
    cnt = ok.sum(0)
    full = cnt == n

    def ajusta(y, x, cols):
        XtX = x.T @ x
        try:
            inv = np.linalg.inv(XtX)
        except np.linalg.LinAlgError:
            return None
        b = inv @ x.T @ y
        e = y - x @ b
        dof = max(len(x) - p, 1)
        s2 = (e ** 2).sum(0) / dof
        se = np.sqrt(np.outer(s2, np.diag(inv)))
        sst = ((y - y.mean(0)) ** 2).sum(0)
        return b.T, b.T / se, e, 1 - (e ** 2).sum(0) / np.where(sst > 0, sst, np.nan)

    if full.any():
        o = ajusta(Y[:, full], X, None)
        if o:
            B[full], T[full], E[:, full], R2[full] = o
    for k in np.flatnonzero(~full & (cnt >= minobs)):
        m = ok[:, k]
        o = ajusta(Y[m, k:k + 1], X[m], None)
        if o:
            B[k], T[k], R2[k] = o[0][0], o[1][0], o[3][0]
            E[m, k] = o[2][:, 0]
    return B, T, E, R2


def ff_diario():
    f = pd.read_parquet(ROOT / "data" / "processed" / "ext2026" / "ff_daily.parquet")
    f.index = pd.DatetimeIndex(f.index)
    return f.rename(columns={"mkt": "mktrf"})


def vix():
    v = pd.read_parquet(ROOT / "data" / "raw" / "yahoo_vix.parquet").set_index("date").vix
    v.index = pd.DatetimeIndex(v.index)
    return v


def wiki_largo(tick):
    """Rentabilidades diarias de WIKI completo desde 2001 para los tickers normalizados (mismo ticker bruto que p30.wiki)."""
    w9 = pd.read_parquet(ROOT / "data" / "raw" / "wiki" / "wiki_2009.parquet", columns=["ticker", "date"])
    w9 = w9[w9.date >= "2010-01-01"]
    w9["t"] = w9.ticker.map(p29.norm)
    w9 = w9[w9.t.isin(tick)]
    elegido = w9.groupby(["t", "ticker"]).size().reset_index().sort_values(0).drop_duplicates("t", keep="last")
    bruto_de = dict(zip(elegido.ticker, elegido.t))
    w = pd.read_parquet(ROOT / "data" / "raw" / "wiki" / "wiki_prices.parquet", columns=["ticker", "date", "adj_close"])
    w = w[(w.date >= INI_LARGO - pd.Timedelta(days=10)) & w.ticker.isin(bruto_de)]
    w["t"] = w.ticker.map(bruto_de)
    cal = ff_diario().index
    A = w.pivot_table(index="date", columns="t", values="adj_close").sort_index()
    A = A[A.index.isin(cal)]
    return A.pct_change(fill_method=None)


# ---------------------------------------------------------------- datos por tramo
def tramo(nom):
    """x (panel), R (rentabilidades diarias largas), PX y VOL (brutos, ventana del tramo), fechas."""
    cal = ff_diario().index
    if nom == "tramo1_WIKI":
        x = pd.read_parquet(ROOT / "data" / "processed" / "p33" / "panel_tramo1_WIKI.parquet")
        E = pd.read_csv(RES / "p30_enlaces.csv")
        tick = sorted(E.t.unique())
        A, PX, VOL, VAF, spy = p30.wiki(tick)
        W = wiki_largo(tick)
        idx = cal[(cal >= INI_LARGO) & (cal <= A.index.max())]
        R = W.reindex(index=idx, columns=A.columns)
        r = A.pct_change(fill_method=None)
        R.loc[R.index >= A.index.min()] = r.reindex(R.index[R.index >= A.index.min()]).values
    elif nom == "tramo2_AlgoSeek":
        x = pd.read_parquet(ROOT / "data" / "processed" / "p33" / "panel_tramo2_AlgoSeek.parquet")
        A2, PX2, VOL2, VAF2, spy2 = p24.precios()
        enl = pd.read_csv(RES / "p4_enlaces_secid_cik.csv").dropna(subset=["cik"])
        enl["sec"] = enl.sec_id.astype(str)
        enl["cik"] = enl.cik.astype(int)
        E = pd.read_csv(RES / "p30_enlaces.csv")
        tick = sorted(E.t.unique())
        A1, PX1, VOL1, _, _ = p30.wiki(tick)
        W = wiki_largo(tick)
        t_de_cik = {}
        for rr in E.itertuples():
            if rr.t in A1.columns:
                n = A1.loc["2016-01-01":"2017-01-03", rr.t].notna().sum()
                if n > t_de_cik.get(int(rr.cik), ("", -1))[1]:
                    t_de_cik[int(rr.cik)] = (rr.t, n)
        corte = pd.Timestamp("2017-01-03")
        idx = cal[(cal >= INI_LARGO) & (cal <= A2.index.max())]
        R = pd.DataFrame(np.nan, idx, A2.columns)
        PX = pd.DataFrame(np.nan, idx, A2.columns)
        VOL = pd.DataFrame(np.nan, idx, A2.columns)
        r2 = A2.pct_change(fill_method=None)
        antes, despues = R.index <= corte, R.index > corte
        for s in A2.columns:      # misma regla de empalme que p32.tramo2
            c = enl[enl.sec == s].sort_values("max").cik
            tw = next((t_de_cik[int(k)][0] for k in c if int(k) in t_de_cik and t_de_cik[int(k)][1] >= 200), None)
            if tw is not None:
                R.loc[antes, s] = W[tw].reindex(R.index[antes]).values if tw in W else np.nan
                PX.loc[R.index < corte, s] = PX1[tw].reindex(R.index[R.index < corte]).values
                VOL.loc[R.index < corte, s] = VOL1[tw].reindex(R.index[R.index < corte]).values
            R.loc[despues, s] = r2[s].reindex(R.index[despues]).values
            PX.loc[R.index >= corte, s] = PX2[s].reindex(R.index[R.index >= corte]).values
            VOL.loc[R.index >= corte, s] = VOL2[s].reindex(R.index[R.index >= corte]).values
        PX, VOL = PX[PX.index >= "2010-01-01"], VOL[VOL.index >= "2010-01-01"]
    else:
        x, A, PX, sector, f = p36.panel()
        x, _, _, _ = p36.recorta(x, A, PX, f, p36.INI_HOLDOUT_SENAL, p36.FIN_SENAL)
        A, PX, VOL, VAF, spy = p36.precios()
        idx = cal[(cal >= A.index.min()) & (cal <= A.index.max())]
        R = A.pct_change(fill_method=None).reindex(idx)
    R = R.where(np.isfinite(R))
    PX, VOL = PX.reindex(index=R.index, columns=R.columns), VOL.reindex(index=R.index, columns=R.columns)
    fechas = sorted(x.date.unique())
    return x.reset_index(drop=True), R, PX, VOL, [pd.Timestamp(d) for d in fechas]


def anuncios():
    """cik -> fechas de 8-K con el apartado 2.02 (resultados), de submissions reciente y antiguos."""
    out = {}
    for f in SUBD.glob("CIK??????????.json"):
        c = int(f.stem[3:])
        bloques = [json.loads(f.read_text())["filings"]["recent"]]
        extra = {g.name: g for d_ in (SUBD, SUBX) for g in d_.glob(f"CIK{c:010d}-submissions-*.json")}
        for g in extra.values():
            bloques.append(json.loads(g.read_text()))
        ds = set()
        for b in bloques:
            for fo, it, dt in zip(b["form"], b["items"], b["filingDate"]):
                if fo == "8-K" and "2.02" in str(it):
                    ds.add(pd.Timestamp(dt))
        out[c] = np.array(sorted(ds), dtype="datetime64[ns]")
    return out


# ---------------------------------------------------------------- señales
def senales_tramo(nom):
    x, R, PX, VOL, fechas = tramo(nom)
    F = ff_diario().reindex(R.index)
    V = vix().reindex(R.index).ffill()
    dV = V.diff()
    tk = list(R.columns)
    col = {t: i for i, t in enumerate(tk)}
    Rv = R.values
    Lv = np.log1p(R).values
    mret, mrf = F.mktret.values, F.rf.values
    mk = np.column_stack([F.mktrf.values, F.smb.values, F.hml.values])
    lm = np.log1p(mret)
    pos = {d: R.index.get_loc(d) for d in fechas}
    # niveles y medias móviles (TrendFactor)
    Lev = (1 + R.fillna(0)).cumprod().where(R.notna())
    mes = R.index.to_period("M")
    fin_mes = pd.Series(R.index, R.index).groupby(mes).max()
    # mensuales
    cnt = R.notna().groupby(mes).sum()
    Rm = ((1 + R.fillna(0)).groupby(mes).prod() - 1).where(cnt >= 10)
    DV = (PX * VOL).where(VOL > 0)
    Q = (DV / Lev).groupby(mes).sum(min_count=10)          # volumen en "acciones de T" salvo un factor A_T / PX_T
    DVm = DV.groupby(mes).sum(min_count=10)
    FM = p39.ff_mensual()
    # tail risk (Kelly y Jiang): tailEX mensual con todas las acciones del tramo
    tail = {}
    for m, g in R.groupby(mes):
        v = g.values.ravel()
        v = v[np.isfinite(v)]
        if len(v) < 1000:
            continue
        q5 = np.quantile(v, .05)
        tail[m] = np.mean(np.log(v[v < q5] / q5))
    tail = pd.Series(tail)
    # TrendFactor: señales de medias móviles al cierre de cada mes y regresiones transversales mensuales
    Lf = Lev.ffill(limit=5)                 # huecos sueltos de WIKI: se arrastra el último nivel hasta 5 días
    MA = {L: (Lf.rolling(L, min_periods=L).mean() / Lf).loc[fin_mes.values] for L in TF_L}
    meses = list(fin_mes.index)
    beta_tf = {}
    for k in range(1, len(meses)):
        Xs = np.column_stack([MA[L].iloc[k - 1].values for L in TF_L])
        y = Rm.loc[meses[k]].reindex(tk).values
        m = np.isfinite(Xs).all(1) & np.isfinite(y)
        if m.sum() >= 50:
            X1 = np.column_stack([np.ones(m.sum()), Xs[m]])
            beta_tf[meses[k]] = np.linalg.lstsq(X1, y[m], rcond=None)[0][1:]
    # anuncios
    AN = anuncios()
    car = {}
    dias = R.index.values
    exc = R.sub(F.mktret, axis=0)
    filas = []
    sic2 = {c: (np.floor(p30.sic_de(int(c)) / 100) if np.isfinite(p30.sic_de(int(c))) else np.nan) for c in x.cik.dropna().unique()}
    g = dict(list(x.groupby("date")))
    for d in fechas:
        i = pos[d]
        mT = pd.Period(d, "M")
        o = pd.DataFrame(index=tk)
        # ---- ventana de un mes (21 días)
        w = slice(i - 20, i + 1)
        Y = Rv[w] - mrf[w, None]
        X1 = np.column_stack([np.ones(21), mk[w, 0]])
        X3 = np.column_stack([np.ones(21), mk[w]])
        Xv = np.column_stack([np.ones(21), mk[w, 0], dV.values[w]])
        if np.isfinite(Xv).all():
            o["betaVIX"] = ols(Y, Xv, 15)[0][:, 2]
        _, _, e1, _ = ols(Y, X1, 15)
        _, _, e3, _ = ols(Y, X3, 15)
        n1 = np.isfinite(e1).sum(0)
        o["RealizedVol"] = np.where(n1 >= 15, np.nanstd(e1, axis=0, ddof=1), np.nan)
        n3 = np.isfinite(e3).sum(0)
        o["IdioVol3F"] = np.where(n3 >= 15, np.nanstd(e3, axis=0, ddof=1), np.nan)
        o["ReturnSkew3F"] = np.where(n3 >= 15, pd.DataFrame(e3).skew().values, np.nan)
        rw = Rv[w]
        o["MaxRet"] = np.where(np.isfinite(rw).sum(0) >= 15, np.nanmax(np.where(np.isfinite(rw), rw, -np.inf), axis=0), np.nan)
        # ---- un año (252 días)
        w = slice(i - 251, i + 1)
        li, lmm = Lv[w], lm[w]
        ok = np.isfinite(li)
        nn = ok.sum(0)
        dm = li - np.nanmean(li, axis=0)
        rmd = lmm - lmm.mean()
        o["CoskewACX"] = np.where(nn >= 150, np.nanmean(dm * (rmd ** 2)[:, None], axis=0) / (np.nanstd(li, axis=0) * rmd.var()), np.nan)
        Yd = Rv[w]
        lags = np.column_stack([np.ones(252)] + [mk[i - 251 - k:i + 1 - k, 0] for k in range(5)])
        Bf, Tf, _, R2f = ols(Yd, lags, 200)
        _, _, _, R2r = ols(Yd, lags[:, :2], 200)
        o["PriceDelayRsq"] = 1 - R2r / R2f
        kk = np.arange(5)
        o["PriceDelaySlope"] = (Bf[:, 1:] @ kk) / Bf[:, 1:].sum(1)
        o["PriceDelayTstat"] = (Tf[:, 1:] @ kk) / Tf[:, 1:].sum(1)
        # ---- BetaFP (Frazzini y Pedersen): correlación con sumas de 3 días en 5 años (mín. 3) y volatilidades de 1 año
        w5 = slice(max(0, i - 1259), i + 1)
        l5 = pd.DataFrame(Lv[w5]).rolling(3).sum()
        m5 = pd.Series(lm[w5]).rolling(3).sum()
        rho = l5.corrwith(m5).values
        n5 = l5.notna().sum().values
        sdi = np.nanstd(li, axis=0, ddof=1)
        o["BetaFP"] = np.where((n5 >= 750) & (nn >= 120), rho * sdi / lmm.std(ddof=1), np.nan)
        # ---- mensuales (rezago k = mes mT - k)
        H = Rm.loc[:mT].iloc[::-1]          # fila 0 = mes de la señal
        H = H.reindex(columns=tk)

        def comp(a, b, minimo):
            s = H.iloc[a:b + 1]
            return ((1 + s).prod(min_count=1) - 1).where(s.notna().sum() >= minimo)

        def media(lst, minimo):
            s = H.iloc[[k for k in lst if k < len(H)]]
            return s.mean().where(s.notna().sum() >= minimo)

        mom6 = comp(1, 5, 5)
        o["IntMom"] = comp(6, 11, 6).values
        o["LRreversal"] = comp(12, 35, 20).values
        o["MRreversal"] = comp(12, 17, 6).values
        o["MomSeasonShort"] = media([11], 1).values
        o["MomSeason06YrPlus"] = media([71, 83, 95, 107, 119], 3).values
        o["MomOffSeason"] = media([k for k in range(12, 60) if k not in (23, 35, 47, 59)], 30).values
        o["MomOffSeason06YrPlus"] = media([k for k in range(60, 120) if k not in (71, 83, 95, 107, 119)], 40).values
        o["Mom12mOffSeason"] = media(list(range(0, 11)), 8).values
        # Beta mensual (60 meses, mín. 20) y ResidualMomentum (FF3 en 36 meses, residuos de los 11 meses previos)
        Hm = H.iloc[:60]
        ffm = FM.reindex(Hm.index)
        okf = ffm.notna().all(1).values
        if okf.sum() >= 20:
            Yb = Hm.values[okf] - ffm.RF.values[okf, None]
            o["Beta"] = ols(Yb, np.column_stack([np.ones(okf.sum()), ffm["Mkt-RF"].values[okf]]), 20)[0][:, 1]
        H36 = H.iloc[1:37]
        f36 = FM.reindex(H36.index)
        if f36.notna().all(1).all():
            _, _, e, _ = ols(H36.values - f36.RF.values[:, None], np.column_stack([np.ones(36), f36[["Mkt-RF", "SMB", "HML"]].values]), 24)
            e11 = e[:11]
            o["ResidualMomentum"] = np.where(np.isfinite(e11).sum(0) >= 9, np.nanmean(e11, 0) / np.nanstd(e11, 0, ddof=1), np.nan)
        # BetaTailRisk: 120 meses (mín. 60)
        Ht = H.iloc[:120]
        tt = tail.reindex(Ht.index).values
        okt = np.isfinite(tt)
        if okt.sum() >= 60:
            o["BetaTailRisk"] = ols(Ht.values[okt], np.column_stack([np.ones(okt.sum()), tt[okt]]), 60)[0][:, 1]
        # TrendFactor: media de los coeficientes de los 12 últimos meses por las señales de hoy
        bs = [beta_tf[m] for m in meses if mT - 11 <= m <= mT and m in beta_tf]
        if len(bs) >= 12:
            S = np.column_stack([MA[L].loc[d].values for L in TF_L])
            o["TrendFactor"] = S @ np.mean(bs, axis=0)
        # ---- volumen (Q y DVm en acciones "de T" o dólares)
        Qh = Q.loc[:mT].iloc[::-1].reindex(columns=tk)
        lev_T = Lev.iloc[i].values
        px_T = PX.iloc[i].values
        qq36 = Qh.iloc[:36]
        o["_sdQ"] = qq36.std().where(qq36.notna().sum() >= 24).values
        q60 = Qh.iloc[:60]
        tt60 = -np.arange(len(q60), dtype=float)
        def tendencia(c):
            v = c.values
            m = np.isfinite(v)
            if m.sum() < 30:
                return np.nan
            return np.polyfit(tt60[m], v[m], 1)[0] / v[m].mean()
        o["VolumeTrend"] = q60.apply(tendencia).values
        o["VolSD"] = o["_sdQ"] * lev_T / px_T
        o["_Q3"] = Qh.iloc[:3].mean().where(Qh.iloc[:3].notna().sum() >= 3).values
        o["_Q6"] = Qh.iloc[:6].mean().where(Qh.iloc[:6].notna().sum() >= 5).values
        dvh = DVm.loc[:mT].iloc[::-1].reindex(columns=tk).iloc[:12]
        o["_DV12"] = dvh.mean().where(dvh.notna().sum() >= 9).values
        o["Price"] = np.log(px_T)
        o["_lev"], o["_mom6"], o["_mom36"] = lev_T, mom6.values, o["LRreversal"].values
        o["_ret0"] = H.iloc[0].values if len(H) else np.nan
        # ---- panel de la fecha
        xx = g[d][["ticker", "date", "cik", "mktcap"]].copy()
        j = o.reindex(xx.ticker)
        j.index = xx.index
        xx = pd.concat([xx, j], axis=1)
        turn = lambda q: q * xx._lev / xx.mktcap      # noqa: E731
        xx["std_turn"] = turn(xx._sdQ)
        t3 = turn(xx._Q3)
        xx["ShareVol"] = np.where(t3 > .10, 1.0, np.where(t3 < .05, 0.0, np.nan))
        xx.loc[t3.isna(), "ShareVol"] = np.nan
        xx["VolMkt"] = xx._DV12 / xx.mktcap
        t6 = turn(xx._Q6)
        dec = pd.qcut(xx._mom6.rank(method="first"), 10, labels=False) + 1 if xx._mom6.notna().sum() >= 50 else np.nan
        alto = t6 >= t6.quantile(2 / 3)
        xx["MomVol"] = pd.Series(dec, index=xx.index).where(alto & xx._mom6.notna())
        q6 = pd.qcut(xx._mom6.rank(method="first"), 5, labels=False)
        q36 = pd.qcut(xx._mom36.rank(method="first"), 5, labels=False)
        xx["MomRev"] = np.where((q6 == 4) & (q36 == 0), 1.0, np.where((q6 == 0) & (q36 == 4), 0.0, np.nan))
        # industria (SIC a 2 dígitos)
        xx["_sic2"] = xx.cik.map(sic2)
        im = {}
        for s_, gg in xx.dropna(subset=["_sic2", "_mom6", "mktcap"]).groupby("_sic2"):
            im[s_] = np.average(gg._mom6, weights=gg.mktcap)
        xx["IndMom"] = xx._sic2.map(im)
        big = pd.Series(np.nan, index=xx.index)
        for s_, gg in xx.dropna(subset=["_sic2", "mktcap"]).groupby("_sic2"):
            if len(gg) < 3:
                continue
            nb = int(np.ceil(.3 * len(gg)))
            top = gg.mktcap.nlargest(nb).index
            v = gg.loc[top, "_ret0"].mean()
            big[gg.index.difference(top)] = v
        xx["IndRetBig"] = big
        # anuncio de resultados más reciente (ventana -1..+2 terminada en T, anuncio en los 92 días previos)
        ar = []
        for t, c in zip(xx.ticker, xx.cik):
            fa = AN.get(int(c)) if pd.notna(c) else None
            v = np.nan
            if fa is not None and len(fa):
                cand = fa[(fa <= np.datetime64(d)) & (fa >= np.datetime64(d - pd.Timedelta(days=92)))]
                for a in cand[::-1]:
                    k0 = np.searchsorted(dias, a)
                    if k0 + 2 <= i and k0 >= 1:
                        key = (t, k0)
                        if key not in car:
                            seg = exc[t].values[k0 - 1:k0 + 3]
                            car[key] = seg.sum() if np.isfinite(seg).all() else np.nan
                        v = car[key]
                        break
            ar.append(v)
        xx["AnnouncementReturn"] = ar
        filas.append(xx[["ticker", "date"] + [c for c in NUEVAS if c in xx]])
        print(nom, d.date(), flush=True) if d.month == 12 else None
    S = pd.concat(filas, ignore_index=True).replace([np.inf, -np.inf], np.nan)
    for c in NUEVAS:
        if c not in S:
            S[c] = np.nan
    return S


def senales():
    cob = {}
    for nom in ("tramo1_WIKI", "tramo2_AlgoSeek", "tramo3_Yahoo"):
        S = senales_tramo(nom)
        S.to_parquet(PROC / f"senales_{nom}.parquet")
        cob[nom] = S[NUEVAS].notna().mean().round(3).to_dict()
        print(nom, "filas", len(S), flush=True)
    (RES / "p40_cobertura_senales.json").write_text(json.dumps(cob, indent=1, ensure_ascii=False))


# ---------------------------------------------------------------- validación (reglas fijadas antes de calcularla)
RHO_DUP = 0.80        # |Spearman| transversal medio con una característica de p32 o con una señal nueva anterior
CORR_MIN_OSAP = 0.30  # correlación mínima entre nuestro largo-corto y el de OSAP (si no, construcción dudosa)
MINORIA_MIN = 0.05    # señales discretas: la clase minoritaria debe tener al menos el 5 % de los datos


def panel_senales():
    out = []
    for nom in ("tramo1_WIKI", "tramo2_AlgoSeek", "tramo3_Yahoo"):
        S = pd.read_parquet(PROC / f"senales_{nom}.parquet")
        S["seg"] = nom
        out.append(S)
    return pd.concat(out, ignore_index=True)


def doc_osap():
    doc = p31.osap()[1]
    return doc[doc["Cat.Signal"] == "Predictor"].set_index("Acronym")


def largo_corto(x, A, fechas, cols, signo):
    """Terciles de la señal bruta (sin quitar sector) con el signo de OSAP, ponderados por capitalización con tope p80."""
    col = {c: i for i, c in enumerate(A.columns)}
    g = dict(list(x.groupby("date")))
    filas = {}
    for d, i, j, r, act in p32.periodos(A, fechas):
        if d not in g:
            continue
        xx = g[d]
        ix = xx.ticker.map(col).values
        ok = act[ix]
        xx, rr = xx[ok], r[ix[ok]]
        mc = xx.mktcap.clip(upper=xx.mktcap.quantile(.8)).values
        fr = {}
        for c in cols:
            v = signo[c] * xx[c].values.astype(float)
            m = np.isfinite(v) & np.isfinite(mc) & (mc > 0)
            if m.sum() < 30:
                continue
            lo, hi = np.quantile(v[m], [1 / 3, 2 / 3])
            Hh, Ll = m & (v >= hi), m & (v <= lo)
            if Hh.sum() == 0 or Ll.sum() == 0 or (Hh == Ll).all():
                continue
            fr[c] = .5 * (rr[Hh] @ mc[Hh] / mc[Hh].sum() - rr[Ll] @ mc[Ll] / mc[Ll].sum())
        filas[pd.Period(d, "M") + 1] = fr
    return pd.DataFrame(filas).T


def validacion():
    doc = doc_osap()
    S = panel_senales()
    R = {"reglas": {"rho_duplicado": RHO_DUP, "corr_min_osap": CORR_MIN_OSAP, "minoria_min": MINORIA_MIN},
         "excluidas_antes": EXCLUIDAS, "ya_en_p32": YA_EN_P32}
    R["cobertura_media"] = S[NUEVAS].notna().mean().round(3).to_dict()
    R["cobertura_por_tramo"] = S.groupby("seg")[NUEVAS].apply(lambda g: g.notna().mean()).round(3).T.to_dict()
    # 1) degeneradas
    deg = {}
    for c in NUEVAS:
        v = S[c].dropna()
        if 0 < v.nunique() <= 2:
            mino = v.value_counts(normalize=True).min()
            deg[c] = float(mino)
    R["discretas_minoria"] = deg
    fuera = {c: f"degenerada: clase minoritaria {v:.1%}" for c, v in deg.items() if v < MINORIA_MIN}
    # 2) panel con p32 y correlaciones transversales
    segs = list(p39.segmentos())
    X = []
    for nom, x, A, PX, sector, f in segs:
        X.append(x.merge(S[S.seg == nom].drop(columns="seg"), on=["ticker", "date"], how="left").assign(seg=nom))
    X = pd.concat(X, ignore_index=True)
    R["filas_panel"] = len(X)
    R["filas_sin_senales"] = int(X[NUEVAS].isna().all(axis=1).sum())
    cols = p32.CHARS + NUEVAS
    rk = X.groupby("date")[cols].rank(pct=True)
    rk["date"] = X.date
    C = rk.groupby("date")[cols].corr().groupby(level=1).mean().loc[cols, cols]
    C.round(3).to_csv(RES / "p40_correlaciones_transversales.csv")
    R["max_rho_con_p32"] = {c: {"rho": float(C.loc[c, p32.CHARS].abs().max()), "con": C.loc[c, p32.CHARS].abs().idxmax()} for c in NUEVAS}
    orden = sorted([c for c in NUEVAS if c not in fuera], key=lambda c: (doc.at[c, "Year"], c))
    aceptadas = []
    for c in orden:
        d32 = R["max_rho_con_p32"][c]
        if d32["rho"] >= RHO_DUP:
            fuera[c] = f"duplicada de {d32['con']} (|rho| {d32['rho']:.2f})"
            continue
        prev = [(abs(C.at[c, a]), a) for a in aceptadas]
        if prev and max(prev)[0] >= RHO_DUP:
            fuera[c] = f"duplicada de {max(prev)[1]} (|rho| {max(prev)[0]:.2f})"
            continue
        aceptadas.append(c)
    # 3) fidelidad frente a OSAP (solo correlaciones; no se guardan medias ni Sharpe)
    G = p31.osap()[0]["liq_ME_gt_NYSE20"]
    signo = {c: float(doc.at[c, "Sign"]) for c in NUEVAS}
    calib = {k: v for k, v in YA_EN_P32.items() if k in G}
    for k, v in calib.items():
        signo[v] = float(doc.at[k, "Sign"])
    LS = []
    for nom, x, A, PX, sector, f in segs:
        xx = X[X.seg == nom]
        LS.append(largo_corto(xx, A, f, NUEVAS + list(calib.values()), signo))
    LS = pd.concat(LS).sort_index()
    LS = LS[~LS.index.duplicated()]
    fid = {}
    for c in NUEVAS:
        if c in G and c in LS:
            j = pd.concat([LS[c], G[c]], axis=1).dropna()
            fid[c] = {"corr": float(j.iloc[:, 0].corr(j.iloc[:, 1])), "meses": len(j)}
    R["corr_con_OSAP"] = fid
    R["calibracion_p32_con_OSAP"] = {}
    for k, v in calib.items():
        j = pd.concat([LS[v], G[k]], axis=1).dropna()
        R["calibracion_p32_con_OSAP"][f"{v}~{k}"] = {"corr": float(j.iloc[:, 0].corr(j.iloc[:, 1])), "meses": len(j)}
    for c in list(aceptadas):
        if c in fid and fid[c]["corr"] < CORR_MIN_OSAP:
            fuera[c] = f"construcción dudosa: corr con OSAP {fid[c]['corr']:.2f}"
            aceptadas.remove(c)
    asig = json.loads((RES / "p37_hechos_previos.json").read_text())["asignacion"]
    R["aceptadas"] = {c: {"familia": asig[c]["tema"], "anio_publicacion": int(doc.at[c, "Year"]), "signo_osap": signo[c],
                          "periodo_cartera_osap": float(doc.at[c, "Portfolio Period"])} for c in aceptadas}
    R["fuera"] = fuera
    # autocorrelación transversal de rangos mes a mes (velocidad de la señal), sin rentabilidades
    ac = {}
    for c in aceptadas:
        P = X.pivot_table(index="date", columns="ticker", values=c)
        ac[c] = float(np.nanmean([P.iloc[k].corr(P.iloc[k - 1], method="spearman") for k in range(1, len(P))]))
    R["autocorrelacion_rangos"] = ac
    (RES / "p40_validacion.json").write_text(json.dumps(R, indent=1, ensure_ascii=False, default=str))
    print("aceptadas", len(aceptadas), aceptadas)
    print("fuera", json.dumps(fuera, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    {"senales": senales, "validacion": validacion}[sys.argv[1]]()
