"""Piloto · paso 26: componente de horizonte corto (preregistro results/p26_preregistro.json).

S1 · deriva tras resultados (EAR alrededor del 8-K 2.02, 60 sesiones, beta neutral con SPY).
S2 · reversión semanal residual (sector GICS, beta y z de la v4), quintiles extremos, neutral por sector.
Ejecución: apertura t+1 y cierre t+1 (decide el cierre). Costes 0,02 $/precio + 6 pb (sensibilidad 10 pb).
Contraste de supervivencia en AlgoSeek 2017-2021 (todos los miembros frente a la lista Darwinex).
"""
import json
import sys
from datetime import time as dtime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES, PROC = ROOT / "results", ROOT / "data" / "processed"
REP = Path("/home/user/replica_muse1/parte2/replica")
SUB = ROOT / "data" / "raw" / "edgar" / "submissions"
OUT = PROC / "p26"
OUT.mkdir(exist_ok=True)
INI, FIN_DIS, INI_VAL = "2012-01-01", "2019-12-31", "2020-01-01"


def norm(t):
    t = str(t).upper().replace(".", "-")
    return "BRK-B" if t == "BRKB" else t


# ---------------------------------------------------------------- datos
def darwinex():
    m = json.loads((REP / "study_2026-12-14" / "data" / "ticker_cik.json").read_text())["mapping"]
    return {norm(t): int(c) for t, c in m.items()}


def spy():
    s = pd.read_parquet(ROOT / "data" / "raw" / "p26" / "spy_yahoo.parquet")
    s.index = pd.to_datetime(s.index).tz_localize(None).normalize()
    f = s["Adj Close"] / s["Close"]
    return s.Open * f, s["Adj Close"]


def hf(tickers):
    b = pd.read_parquet(PROC / "ext2026" / "daily_bars.parquet")
    b = b[b.ticker.isin(tickers)]
    b["date"] = pd.to_datetime(b.date)
    piv = lambda c: b.pivot_table(index="date", columns="ticker", values=c).sort_index()
    return piv("open"), piv("close")


def miembros_hf(fechas, cols):
    """Máscara de pertenencia al S&P 500 por día, con ticker actual (p17: clave histórica -> ticker)."""
    c = pd.read_csv(ROOT / "data" / "raw" / "sp500_components.csv")
    c["date"] = pd.to_datetime(c.date)
    mp = pd.read_csv(RES / "p17_mapeo_tickers.csv").dropna(subset=["ticker"])
    k2t = {norm(k): norm(t) for k, t in zip(mp.key, mp.ticker)}
    c = c.set_index("date").reindex(fechas, method="ffill")
    idx = {t: j for j, t in enumerate(cols)}
    M = np.zeros((len(fechas), len(cols)), bool)
    cache = {}
    for i, s in enumerate(c.tickers.values):
        if s not in cache:
            cache[s] = [idx[x] for x in {k2t.get(norm(t), norm(t)) for t in s.split(",")} if x in idx]
        M[i, cache[s]] = True
    return pd.DataFrame(M, fechas, cols)


def anuncios(ciks):
    """Día 0 de cada 8-K con item 2.02: aceptado tras las 16:00 de Nueva York -> sesión siguiente."""
    filas = []
    for c in set(ciks):
        for f in SUB.glob(f"CIK{c:010d}*.json"):
            d = json.loads(f.read_text())
            r = d.get("filings", {}).get("recent", d)
            if "form" not in r:
                continue
            for fo, it, ac in zip(r["form"], r.get("items", [""] * len(r["form"])), r.get("acceptanceDateTime", [""] * len(r["form"]))):
                if fo == "8-K" and "2.02" in (it or "") and ac:
                    filas.append((c, ac))
    a = pd.DataFrame(filas, columns=["cik", "ac"]).drop_duplicates()
    t = pd.to_datetime(a.ac, utc=True).dt.tz_convert("America/New_York")
    a["fecha"] = t.dt.tz_localize(None).dt.normalize()
    a["tras_cierre"] = t.dt.time >= dtime(16, 0)
    return a


def dia0(a, cal):
    """Índice de sesión del día 0."""
    pos = cal.searchsorted(a.fecha.values)                     # primera sesión >= fecha
    en_sesion = (pos < len(cal)) & (cal[np.minimum(pos, len(cal) - 1)] == a.fecha.values)
    pos = np.where(en_sesion & a.tras_cierre.values, pos + 1, pos)
    a = a.assign(i0=pos)
    return a[a.i0 + 2 < len(cal)].drop_duplicates(["cik", "i0"])


def betas(C, s):
    r, rs = C.pct_change(fill_method=None), s.pct_change(fill_method=None)
    v = rs.rolling(252, min_periods=126).var()
    return r.rolling(252, min_periods=126).cov(rs).div(v, axis=0)


# ---------------------------------------------------------------- motor
def simula(T, O, C, PX, modo, extra_pb=6.0, banda=0.0):
    """T: pesos objetivo decididos al cierre de cada fecha (filas = fechas de decisión).
    modo 'apertura': se ejecuta en la apertura de la sesión siguiente; 'cierre': en su cierre.
    Si falta el precio al ejecutar, la posición se cierra al último precio (coste 40 pb)."""
    cal = C.index
    Cv, Ov = C.values, O.values
    Cf = C.ffill().values
    rc = np.nan_to_num(Cv / np.vstack([np.full(C.shape[1], np.nan), Cf[:-1]]) - 1)
    ron = np.nan_to_num(Ov / np.vstack([np.full(C.shape[1], np.nan), Cf[:-1]]) - 1)
    rin = np.nan_to_num(Cv / Ov - 1)
    rin = np.where(np.isfinite(Ov), rin, rc)
    ron = np.where(np.isfinite(Ov), ron, 0)
    bps = np.clip(.02 / PX.values * 1e4 + extra_pb, None, 40)
    bps = np.where(np.isfinite(bps), bps, 40) / 1e4
    dec = {cal.get_loc(d): v for d, v in zip(T.index, T.values)}
    w = np.zeros(C.shape[1])
    H = np.zeros((len(cal), 4))
    for k in range(1, len(cal)):
        tgt = dec.get(k - 1)
        if tgt is None:
            g = w @ rc[k]
            w = w * (1 + rc[k]) / (1 + g)
            H[k] = (g, 0, 0, np.abs(w).sum())
            continue
        tgt = np.nan_to_num(tgt)
        ok = np.isfinite(Cv[k]) if modo == "cierre" else np.isfinite(Ov[k])
        if modo == "apertura":
            g1 = w @ ron[k]
            w = w * (1 + ron[k]) / (1 + g1)
        else:
            g1 = w @ rc[k]
            w = w * (1 + rc[k]) / (1 + g1)
        new = np.where(ok, tgt, 0.)
        if banda > 0:
            keep = (np.abs(new - w) < banda) & (new != 0) & (w != 0)
            new = np.where(keep, w, new)
        dw = np.abs(new - w)
        coste = float(dw @ bps[k])
        if modo == "apertura":
            g2 = new @ rin[k]
            g = (1 + g1) * (1 + g2) - 1 - coste
            w = new * (1 + rin[k]) / (1 + g2)
        else:
            g = g1 - coste
            w = new
        H[k] = (g, coste, dw.sum() / 2, np.abs(new).sum())
    h = pd.DataFrame(H, cal, ["neto", "coste", "rotacion", "bruto_pos"])
    h["bruto"] = h.neto + h.coste
    return h


# ---------------------------------------------------------------- señales
def s1_objetivos(C, U, ev, B, cal, hasta=None):
    """Clasificación EAR frente a 90 días previos; 30 % / 30 %; 60 sesiones; beta neutral con SPY (última columna)."""
    r = C.pct_change(fill_method=None)
    rs = r["SPY"].values
    R = r.values
    cols = {t: j for j, t in enumerate(C.columns)}
    e = []
    for _, x in ev.iterrows():
        j, i0 = cols[x.tk], int(x.i0)
        if i0 - 1 < 1 or i0 + 1 >= len(cal):
            continue
        ear = np.nansum(R[i0 - 1:i0 + 2, j] - rs[i0 - 1:i0 + 2])
        if np.isnan(R[i0 - 1:i0 + 2, j]).any() or not U.values[i0 + 1, j]:
            continue
        e.append((i0 + 1, j, ear))
    e = pd.DataFrame(e, columns=["idec", "j", "ear"]).sort_values("idec")
    fe = cal[e.idec.values]
    pct = np.full(len(e), np.nan)
    ears, fechas = e.ear.values, fe.values
    lo = np.searchsorted(fechas, fechas - np.timedelta64(90, "D"), "right")
    hi = np.searchsorted(fechas, fechas, "right")
    for n in range(len(e)):
        w = ears[lo[n]:hi[n]]
        if len(w) >= 50:
            pct[n] = (w < ears[n]).mean() + .5 * (w == ears[n]).mean()
    e["lado"] = np.where(pct >= .7, 1, np.where(pct <= .3, -1, 0))
    e = e[(e.lado != 0) & np.isfinite(pct)]
    estado = np.zeros(C.shape[1])
    fin = np.full(C.shape[1], -1)
    por_dia = e.groupby("idec")
    T = np.zeros((len(cal), C.shape[1]))
    j_spy = cols["SPY"]
    Bv = np.nan_to_num(B.values, nan=1.0)
    for k in range(len(cal)):
        if k in por_dia.groups:
            for _, x in por_dia.get_group(k).iterrows():
                estado[int(x.j)], fin[int(x.j)] = x.lado, k + 59      # en cartera de k+1 (ejecución) a k+60
        estado[fin < k] = 0
        act = (estado != 0) & U.values[k] & np.isfinite(C.values[k])
        L, S = act & (estado > 0), act & (estado < 0)
        if L.sum() == 0 or S.sum() == 0:
            continue
        w = np.where(L, .5 / L.sum(), 0) + np.where(S, -.5 / S.sum(), 0)
        w[j_spy] = -(w @ Bv[k])
        T[k] = w / np.abs(w).sum()
    T = pd.DataFrame(T, cal, C.columns)
    return T if hasta is None else T.loc[:hasta]


def viernes(cal):
    s = pd.Series(cal, cal)
    return s.groupby(cal.to_period("W-FRI")).max().values


def s2_objetivos(C, U, B, sector, Z=None):
    """Residuo del retorno de 5 días sobre sector, beta (y z de la v4); quintiles extremos; neutral por sector."""
    cal = C.index
    out = {}
    secs = pd.Series(sector).reindex(C.columns).fillna("Other").values
    usec = np.unique(secs)
    D = (secs[:, None] == usec[None, :]).astype(float)
    for d in viernes(cal):
        k = cal.get_loc(d)
        if k < 5:
            continue
        r5 = C.values[k] / C.values[k - 5] - 1
        ok = U.values[k] & np.isfinite(r5) & (C.columns != "SPY")
        if ok.sum() < 100:
            continue
        X = [D[ok], np.nan_to_num(B.values[k, ok], nan=1.0)[:, None]]
        if Z is not None:
            z = Z.get(pd.Timestamp(d))
            if z is not None:
                X.append(np.nan_to_num(z.reindex(C.columns).values[ok]))
        X = np.column_stack(X)
        y = r5[ok]
        y = np.clip(y, *np.quantile(y, [.01, .99]))
        res = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
        q = pd.Series(res).rank(pct=True).values
        lado = np.zeros(C.shape[1])
        idx = np.flatnonzero(ok)
        lado[idx[q <= .2]], lado[idx[q > .8]] = 1, -1            # reversión: compra perdedores
        w = np.zeros(C.shape[1])
        tot = (lado != 0).sum()
        for s in usec:
            m = secs == s
            nl, ns = (lado[m] > 0).sum(), (lado[m] < 0).sum()
            if nl and ns:
                b = (nl + ns) / tot
                w[m & (lado > 0)], w[m & (lado < 0)] = b / 2 / nl, -b / 2 / ns
        if np.abs(w).sum() > 0:
            out[pd.Timestamp(d)] = w / np.abs(w).sum()
    return pd.DataFrame(out, index=C.columns).T


def z_v4(cal):
    """z de los 17 factores de la v4 (réplica), del último fin de mes <= cada viernes."""
    sys.path[:0] = [str(REP / "study_v4_2026-12-15" / "scripts"), str(REP / "study_v3_2026-12-15" / "scripts"), str(REP)]
    import cartera_v4 as cv
    import v3
    base = pd.read_parquet(v3.D / "panel_monthly_raw.parquet")
    p = pd.read_parquet(cv.D / "panel_v4.parquet").merge(base[["ticker", "date", "rev1m"]], on=["ticker", "date"], how="left")
    z = cv.normaliza(p)
    z["ticker"] = z.ticker.map(norm)
    zc = ["z_" + c for c in cv.ADM]
    meses = {d: g.set_index("ticker")[zc] for d, g in z.groupby("date")}
    md = np.array(sorted(meses))
    Z = {}
    for d in viernes(cal):
        i = md.searchsorted(np.datetime64(d), "right") - 1
        if i >= 0:
            Z[pd.Timestamp(d)] = meses[md[i]]
    return Z


# ---------------------------------------------------------------- métricas
def mensual(h):
    return (1 + h.neto).groupby(h.index.to_period("M")).prod() - 1


def nw_t(x, L=6):
    x = np.asarray(x, float)
    n, m = len(x), x.mean()
    u = x - m
    g = [u[k:] @ u[:n - k] / n for k in range(L + 1)]
    v = g[0] + 2 * sum((1 - k / (L + 1)) * g[k] for k in range(1, L + 1))
    return m / np.sqrt(v / n)


def met(m):
    if len(m) < 6:
        return {}
    e = (1 + m).cumprod()
    return {"meses": len(m), "ret_anual": float(m.mean() * 12), "vol": float(m.std() * 12 ** .5),
            "sharpe": float(m.mean() / m.std() * 12 ** .5), "t_NW6": float(nw_t(m.values)),
            "max_dd": float((e / e.cummax().clip(lower=1) - 1).min())}


def dsr(m, N, var_sr):
    from scipy.stats import norm as N01, skew, kurtosis
    sr = m.mean() / m.std()
    g = 0.5772156649
    e_max = np.sqrt(var_sr) * ((1 - g) * N01.ppf(1 - 1 / N) + g * N01.ppf(1 - 1 / (N * np.e))) if N > 1 else 0
    T = len(m)
    den = np.sqrt(1 - skew(m) * sr + (kurtosis(m, fisher=False) - 1) / 4 * sr ** 2)
    return float(N01.cdf((sr - e_max) * np.sqrt(T - 1) / den))


def v4_mensual():
    b = pd.read_csv(REP / "study_v4_2026-12-15" / "output" / "backtest_v4.csv", parse_dates=["senal"])
    s = b.set_index(b.senal.dt.to_period("M") + 1).neto        # señal de fin de mes -> retorno del mes siguiente
    assert s.index.is_unique
    return s


# ---------------------------------------------------------------- AlgoSeek
def algoseek(dz_ciks, so, sc):
    d = pd.read_parquet("/home/user/mlft/data/equities/market/sp500/daily_bars.parquet")
    d["date"] = pd.to_datetime(d.date)
    d["sec"] = d.sec_id.astype(str)
    d["aj"] = d.close * d.adj_factor
    d["ao"] = d.open * d.adj_factor
    piv = lambda c: d.pivot(index="date", columns="sec", values=c).sort_index()
    C, O, PX = piv("aj"), piv("ao"), piv("close")
    C["SPY"], O["SPY"], PX["SPY"] = sc.reindex(C.index), so.reindex(C.index), 400.0
    enl = pd.read_csv(RES / "p4_enlaces_secid_cik.csv").dropna(subset=["cik"])
    cortes = {(34899, 701221): (None, "2018-12-20"), (34899, 1739940): ("2018-12-20", None),
              (1510642, 1649338): (None, "2018-04-04"), (1510642, 1730168): ("2018-04-04", None)}
    sys.path.insert(0, str(ROOT / "src"))
    import p8_sectors as p8
    sm = p8.sectors()
    sm.index = sm.index.astype(str)
    return C, O, PX, enl, cortes, sm


def corre(C, O, PX, U, ev, B, sector, Z, etiqueta, modos=("cierre", "apertura"), costes=(6.0, 10.0)):
    cal = C.index
    R = {}
    T1 = s1_objetivos(C, U, ev, B, cal)
    T2 = s2_objetivos(C, U, B, sector, Z)
    for nom, T, banda in (("S1", T1, 0.0), ("S2", T2, 0.001)):
        for modo in modos:
            for pb in costes:
                if modo == "apertura" and pb != 6.0:
                    continue
                h = simula(T, O, C, PX, modo, pb, banda)
                h.to_parquet(OUT / f"{etiqueta}_{nom}_{modo}_{int(pb)}.parquet")
                R[(nom, modo, pb)] = h
                print(etiqueta, nom, modo, pb, json.dumps(met(mensual(h).loc[str(cal[0].year + 1):]), default=float), flush=True)
    return R


def main():
    dz = darwinex()
    so, sc = spy()
    O, C = hf(list(dz))
    cal = C.index[(C.index >= "2011-01-03") & (C.index <= sc.index.max())]
    O, C = O.reindex(cal), C.reindex(cal)
    C["SPY"], O["SPY"] = sc.reindex(cal), so.reindex(cal)
    PX = C.copy()                                  # precio ajustado por splits como aproximación del real (coste conservador)
    U = miembros_hf(cal, C.columns)
    U["SPY"] = False
    B = betas(C, C["SPY"])
    sector = pd.read_csv(REP / "data" / "darwinex_zero_por_sector_2026-12-14.csv")
    sector = {norm(t): s for t, s in zip(sector.ticker, sector.sector_gics)}
    a = dia0(anuncios(dz.values()), cal)
    c2t = {}
    for t, c in dz.items():
        if t in C.columns:
            c2t.setdefault(c, []).append(t)
    ev = pd.DataFrame([(t, i0) for c, i0 in zip(a.cik, a.i0) for t in c2t.get(c, [])], columns=["tk", "i0"])
    print("anuncios", len(ev), "universo medio", U.sum(axis=1).loc[INI:].mean(), flush=True)
    Z = z_v4(cal)
    R = corre(C, O, PX, U, ev, B, sector, Z, "hf")

    # ---- contraste de supervivencia en AlgoSeek 2017-2021 (sin z de la v4; sectores FF12)
    Ca, Oa, PXa, enl, cortes, sm = algoseek(dz, so, sc)
    cal_a = Ca.index
    Ba = betas(Ca, Ca["SPY"])
    aa = dia0(anuncios(enl.cik.astype(int)), cal_a)
    filas = []
    for s, c in zip(enl.sec_id, enl.cik.astype(int)):
        a0, b0 = cortes.get((int(s), c), (None, None))
        x = aa[aa.cik == c]
        if a0:
            x = x[cal_a[np.minimum(x.i0, len(cal_a) - 1)] > pd.Timestamp(a0)]
        if b0:
            x = x[cal_a[np.minimum(x.i0, len(cal_a) - 1)] <= pd.Timestamp(b0)]
        filas += [(str(s), i0) for i0 in x.i0]
    eva = pd.DataFrame(filas, columns=["tk", "i0"]).drop_duplicates()
    cik_de = dict(zip(enl.sec_id.astype(str), enl.cik.astype(int)))
    viv = Ca.notna() & Ca.shift(-1).notna()
    viv["SPY"] = False
    dzc = set(dz.values())
    brazos = {"TODOS": viv, "LISTA_DARWINEX": viv & np.array([cik_de.get(s, -1) in dzc for s in Ca.columns])[None, :]}
    secA = {s: sm.get(s, "Other") for s in Ca.columns}
    RA = {b: corre(Ca, Oa, PXa, Ub, eva, Ba, secA, None, f"algo_{b}", modos=("cierre",), costes=(6.0,)) for b, Ub in brazos.items()}

    # ---- resumen
    res = {"pruebas": {}, "supervivencia_algoseek_2017_2021": {}, "combinacion": {}}
    for (nom, modo, pb), h in R.items():
        m = mensual(h)
        res["pruebas"][f"{nom}|{modo}|{int(pb)}pb"] = {
            "diseno_2012_2019": met(m.loc["2012":"2019"]), "validacion_2020_2026": met(m.loc["2020":]),
            "rotacion_diaria_media": float(h.rotacion.loc[INI:].mean()), "coste_anual": float(h.coste.loc[INI:].sum() / (len(h.loc[INI:]) / 252))}
    for nom in ("S1", "S2"):
        mt = mensual(RA["TODOS"][(nom, "cierre", 6.0)]).loc["2017-04":"2021-12"]
        md = mensual(RA["LISTA_DARWINEX"][(nom, "cierre", 6.0)]).loc["2017-04":"2021-12"]
        dif = md - mt
        res["supervivencia_algoseek_2017_2021"][nom] = {"TODOS": met(mt), "LISTA_DARWINEX": met(md),
            "dif_sharpe_lista_menos_todos": met(md)["sharpe"] - met(mt)["sharpe"], "dif_media_anual": float(dif.mean() * 12),
            "t_NW6_dif": float(nw_t(dif.values))}
    v4 = v4_mensual()
    comp = {"v4": v4, "S1": mensual(R[("S1", "cierre", 6.0)]), "S2": mensual(R[("S2", "cierre", 6.0)])}
    M = pd.DataFrame(comp).loc["2012-01":"2026-11"].dropna()
    sd = M.loc[:"2019-12"].std()
    a_ = (1 / sd) / (1 / sd).sum()
    M["COMBINADA"] = M[["v4", "S1", "S2"]] @ a_
    res["combinacion"] = {"pesos_capital_fijados_2012_2019": a_.round(4).to_dict(),
                          "corr_con_v4_2012_2026": M.corr()["v4"].round(3).to_dict(),
                          "corr_con_v4_2020_2026": M.loc["2020-01":].corr()["v4"].round(3).to_dict(),
                          **{k: {"diseno": met(M[k].loc[:"2019-12"]), "validacion": met(M[k].loc["2020-01":])} for k in M}}
    # DSR (validación) con varianza nula 1/T y N = 5 (este estudio) y N = 100 (aprox. del proyecto)
    for k in ("S1", "S2", "COMBINADA"):
        x = M[k].loc["2020-01":]
        res["combinacion"][k]["DSR"] = {f"N={n}": dsr(x.values, n, 1 / len(x)) for n in (5, 100)}
    (RES / "p26_resultado.json").write_text(json.dumps(res, indent=1, default=float, ensure_ascii=False))
    M.to_csv(RES / "p26_series_mensuales.csv")
    print(json.dumps(res["combinacion"], indent=1, default=float))
    print(json.dumps(res["supervivencia_algoseek_2017_2021"], indent=1, default=float))


if __name__ == "__main__":
    main()
