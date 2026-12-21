"""p30 · contraste de supervivencia de la v4 y de B en 2012-2017 con WIKI Prices (preregistro results/p30_preregistro.json).

Reutiliza sin modificarlos: p24 (características de precio, motor simula, pesos bayesianos), p28 (señales B, limpieza,
grupos SIC) y la réplica de Muse1 (cartera_v4, factores_v4, build_fundamentals). Cambia solo la fuente de precios
(WIKI), el universo (miembros del S&P 500 en cada fecha) y el enlace ticker -> CIK (results/p30_enlaces.csv).
"""
import json
import sys
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES, PROC = ROOT / "results", ROOT / "data" / "processed" / "p30"
PROC.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "src"))
import p24_supervivencia as p24  # noqa: E402  (fija bf.CACHE al piloto y cv.ADM a 14 factores)
import p28_sectorial as p28  # noqa: E402
import p29_wiki_cobertura as p29  # noqa: E402
import p8_sectors as p8  # noqa: E402
from p3_fundamentals import shares_series  # noqa: E402

cv, fv, bf = p24.cv, p24.fv, p24.bf
REP = p24.REP
CFD = ROOT / "data" / "raw" / "edgar" / "companyfacts"
SUBD = ROOT / "data" / "raw" / "edgar" / "submissions"
INI_S, FIN_S = pd.Timestamp("2012-01-01"), pd.Timestamp("2017-12-31")


# ---------------------------------------------------------------- datos
def wiki(tickers):
    w = pd.read_parquet(ROOT / "data" / "raw" / "wiki" / "wiki_2009.parquet")
    spy0 = pd.read_parquet(REP / "study_v4_2026-12-15" / "data" / "adj_2005.parquet")["SPY"]
    w = w[(w.date >= "2010-01-01") & w.date.isin(spy0.index)].copy()   # quita filas sueltas en festivos (errores de WIKI)
    w["t"] = w.ticker.map(p29.norm)
    w = w[w.t.isin(tickers)]
    n = w.groupby(["t", "ticker"]).size().reset_index().sort_values(0).drop_duplicates("t", keep="last")
    w = w[w.ticker.isin(n.ticker)]
    piv = lambda c: w.pivot(index="date", columns="t", values=c).sort_index()
    A, PX, VOL = piv("adj_close"), piv("close"), piv("volume")
    VAF = piv("split_ratio").reindex(A.index).fillna(1.0)
    VAF = VAF.where(VAF > 0, 1.0).cumprod().where(PX.notna())     # factor de split acumulado (crece con cada split)
    spy = pd.read_parquet(REP / "study_v4_2026-12-15" / "data" / "adj_2005.parquet")["SPY"].reindex(A.index)
    assert spy.notna().all()
    return A, PX, VOL, VAF, spy


def acciones_pit(ciks):
    sh = pd.read_parquet(ROOT / "data" / "processed" / "shares_pit.parquet")
    nuevos = [c for c in ciks if c not in set(sh.cik)]
    extra = []
    for c in nuevos:
        f = CFD / f"CIK{c:010d}.json"
        if f.exists():
            s = shares_series(json.loads(f.read_text()))
            if len(s):
                s["cik"] = c
                extra.append(s)
    sh = pd.concat([sh] + extra, ignore_index=True)
    sh["end"], sh["filed"] = pd.to_datetime(sh.end), pd.to_datetime(sh.filed)
    return {c: g.sort_values(["end", "filed"]) for c, g in sh.groupby("cik")}


def miembros_por_fecha(fechas):
    M = p29.miembros()
    out = {}
    for d in fechas:
        out[d] = {r.t for r in M.itertuples() if any(a <= d < b for a, b in r.intervalos)}
    return out


def cik_en_fecha(E):
    """t -> lista de (desde, cik); el CIK válido en d es el último con desde <= d (o el primero si d es anterior)."""
    D = {}
    for t, g in E.sort_values("desde").groupby("t"):
        D[t] = [(pd.Timestamp(r.desde), int(r.cik)) for r in g.itertuples()]
    def f(t, d):
        L = D.get(t)
        if not L:
            return None
        c = L[0][1]
        for a, k in L:
            if a <= d:
                c = k
        return c
    return f, D


def sic_de(cik):
    try:
        v = json.loads((SUBD / f"CIK{cik:010d}.json").read_text()).get("sic")
        return float(v) if v not in (None, "") else np.nan
    except Exception:
        return np.nan


# ---------------------------------------------------------------- fundamentales (copia de p24.fundamentales con enlace por fecha)
def fundamentales(pares, fechas, PX, VAF, sh):
    filas = []
    first = VAF.apply(lambda s: s.first_valid_index())
    for cik, items in pares.items():                 # items: lista de (ticker, fechas válidas)
        F = bf.load_facts(int(cik)) if (CFD / f"CIK{int(cik):010d}.json").exists() else {}
        fs = sorted({d for _, ds in items for d in ds})
        fo = {r["date"]: r for r in fv._uno((str(cik), int(cik), fs))} if F else {}
        for d in fs:
            cut = d - pd.Timedelta(days=1)
            r = bf.snapshot(F, d.date()) if F else {}
            n, e = p24.acciones(int(cik), cut, sh)
            f = fo.get(d, {})
            at1 = f.get("at1", np.nan)
            chtax = (f.get("txtq0", np.nan) - f.get("txtq1", np.nan)) / at1 if at1 and at1 > 0 else np.nan
            for s, ds in items:
                if d not in ds or s not in PX.columns or pd.isna(PX.at[d, s]):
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
    return x[["ticker", "date", "cik", "mktcap", "log_mktcap", "assets", "BM", "EP", "PayoutYield", "RoE",
              "EarningsSurprise", "RevenueSurprise", "AssetGrowth", "ChTax"]]


# ---------------------------------------------------------------- señales B (como p28.algoseek, con CIK por fecha)
def senales_B(ctrl, G, pares, fechas, VAF, sh):
    filas = []
    for cik, items in pares.items():
        for s, ds in items:
            g = G.get(s)
            if g not in p28.GRUPOS_B:
                continue
            ds = sorted(ds)
            x = ctrl[ctrl.ticker == s].set_index("date")
            emi = {}
            if g == p28.SW and int(cik) in sh:
                z = sh[int(cik)]
                for d in ds:
                    cut = d - pd.Timedelta(days=1)
                    k = z[(z.filed <= cut) & ((cut - z.end).dt.days <= 400)]
                    if k.empty:
                        continue
                    e0, n0 = k.end.iloc[-1], k.shares.iloc[-1]
                    k1 = z[(z.filed <= cut) & ((z.end - (e0 - pd.Timedelta(days=365))).abs().dt.days <= 45)]
                    if k1.empty:
                        continue
                    e1, n1 = k1.end.iloc[-1], k1.shares.iloc[-1]
                    v = VAF[s].dropna()
                    f0 = v.loc[:e0].iloc[-1] if v.loc[:e0].size else v.iloc[0]
                    f1 = v.loc[:e1].iloc[-1] if v.loc[:e1].size else v.iloc[0]
                    emi[d] = n0 / (n1 * f0 / f1) - 1
            for r in p28.senales_empresa(int(cik), g, ds, CFD, x.mktcap.to_dict(), {}, emi):
                filas.append({"ticker": s, "cik": int(cik), **r})
    S = pd.DataFrame(filas)
    if "dif_ingreso" in S:
        S["dif_ingreso"] = np.nan
        for (s, c), idx in S[S.ticker.map(G) == p28.SW].groupby(["ticker", "cik"]).groups.items():
            H_ = p28.hechos(CFD / f"CIK{int(c):010d}.json", p28.T_ID + ["Assets"])
            for i in idx:
                d = S.at[i, "date"]
                corte = d.date() - timedelta(days=1)
                at, _ = p28.instante(H_.get("Assets", []), corte)
                for t in p28.T_ID:
                    if t in H_:
                        v0, e0 = p28.instante(H_[t], corte)
                        v1, _ = p28.instante(H_[t], corte, 365, e0)
                        if np.isfinite(v0) and np.isfinite(v1):
                            S.at[i, "dif_ingreso"] = (v0 - v1) / at if at and at > 0 else np.nan
                            break
    return S.drop(columns=["cik"])


# ---------------------------------------------------------------- métricas
def mes(h):
    s = h.neto.copy()
    s.index = pd.DatetimeIndex(h.senal).to_period("M") + 1
    return s


def resumen(a, b):
    """a = TODOS, b = LISTA_DARWINEX (series mensuales netas)."""
    j = pd.concat([a.rename("todos"), b.rename("lista")], axis=1).dropna()
    mt, ml = p28.met(j["todos"]), p28.met(j["lista"])
    d = j["lista"] - j["todos"]
    return {"TODOS": mt, "LISTA_DARWINEX": ml, "dif_sharpe_lista_menos_todos": ml["sharpe"] - mt["sharpe"],
            "dif_ret_anual": float(d.mean() * 12), "t_NW6_dif": float(p28.nw_t(d.values)),
            "corr": float(j["todos"].corr(j["lista"])), "meses": len(j)}


def p28b_grupo(X, A, grupos, col):
    """Exploratorio (método p28b): larga-corta dentro del grupo, pesos ∝ z, bruto y cubierto de beta."""
    idx = A.index
    sig = lambda d: idx[min(idx.searchsorted(d, side="right"), len(idx) - 1)]
    fechas = sorted(X.date.unique())
    spy = A.attrs["spy"]
    out = []
    for a, b in zip(fechas[:-1], fechas[1:]):
        e0, e1 = sig(a), sig(b)
        x = X[(X.date == a) & X.grupo.isin(grupos) & X[col].notna()]
        if len(x) < 10:
            continue
        r = (A.loc[e1, x.ticker] / A.loc[e0, x.ticker] - 1).values
        ok = np.isfinite(r)
        if ok.sum() < 10:
            continue
        z = x[col].values[ok]
        w = z - z.mean()
        w = w / (np.abs(w).sum() / 2)
        bp = float(np.nansum(w * np.nan_to_num(x.beta.values[ok], nan=np.nanmedian(x.beta.values[ok]))))
        out.append((pd.Period(b, "M"), float(w @ r[ok]) - bp * float(spy.loc[e1] / spy.loc[e0] - 1)))
    s = pd.Series(dict(out))
    return {"sharpe_cubierto": float(s.mean() / s.std() * 12 ** .5), "meses": len(s)}


# ---------------------------------------------------------------- principal
def main():
    E = pd.read_csv(RES / "p30_enlaces.csv")
    cik_de, CADENA = cik_en_fecha(E)
    tick = sorted(E.t.unique())
    A, PX, VOL, VAF, spy = wiki(tick)
    me = pd.Series(A.index, A.index).groupby(A.index.to_period("M")).max()
    fechas = [pd.Timestamp(d) for d in me.values if INI_S <= d <= FIN_S]
    MB = miembros_por_fecha(fechas)
    ciks = sorted(E.cik.unique())
    sh = acciones_pit(ciks)

    # pares cik -> [(ticker, fechas en que es miembro y ese CIK es el válido)]
    pares = {}
    for t in tick:
        ds = [d for d in fechas if t in MB[d] and t in A.columns]
        for d in ds:
            c = cik_de(t, d)
            pares.setdefault(c, {}).setdefault(t, []).append(d)
    pares = {c: [(t, set(ds)) for t, ds in v.items()] for c, v in pares.items()}
    print("fechas", len(fechas), fechas[0].date(), fechas[-1].date(), "| tickers con precio", sum(t in A.columns for t in tick),
          "| miembros medios por fecha", np.mean([len(MB[d]) for d in fechas]), flush=True)

    pc = p24.chars_precio(A, PX, VOL, spy, fechas)
    cache = PROC / "fund.parquet"
    if cache.exists():
        fu = pd.read_parquet(cache)
    else:
        fu = fundamentales(pares, fechas, PX, VAF, sh)
        fu.to_parquet(cache)
    assert not fu.duplicated(["ticker", "date"]).any()
    x = pc.merge(fu, on=["ticker", "date"], how="inner")
    x = x[[np.isfinite(A.at[d, s]) for s, d in zip(x.ticker, x.date)]]
    x = x[[s in MB[d] for s, d in zip(x.ticker, x.date)]].reset_index(drop=True)

    sic_t = {t: sic_de(cik_de(t, fechas[-1]) or 0) for t in tick}
    ff = {t: p8.ff12(v) for t, v in sic_t.items()}
    x["sector"] = x.ticker.map(ff).fillna("Other")
    dz = set(json.loads((REP / "study_2026-12-14" / "data" / "ticker_cik.json").read_text())["mapping"].values())
    en_lista = {t: any(c in dz for _, c in CADENA[t]) for t in tick}
    print("valores por fecha (panel)", x.groupby("date").size().mean(), "| en lista Darwinex:", sum(en_lista.values()), "de", len(tick), flush=True)

    sec = np.array([ff.get(t, "Other") for t in A.columns], dtype=object)
    sec = np.where(pd.isna(sec), "Other", sec).astype(str)
    G = {t: p28.grupo_sic(v) for t, v in sic_t.items()}
    secG = np.array([G.get(t, "Otro") for t in A.columns])

    # ---------- v4
    xv = x.copy()
    for k, s in p24.SIGNO.items():
        xv[k] = s * xv[k]
    brazos = {"TODOS": xv, "LISTA_DARWINEX": xv[xv.ticker.map(en_lista)]}
    QV, HV = {}, {}
    for nom, p in brazos.items():
        p = p.reset_index(drop=True)
        FR = cv.retornos_factores(p, A, spy)
        W = p24.pesos_por_anio(FR, fechas)
        QV[nom] = cv.scores(cv.normaliza(p), W)
        HV[nom] = p24.simula(A, PX, sec, QV[nom])
        print("v4", nom, p28.met(mes(HV[nom])), flush=True)

    # ---------- B
    cacheS = PROC / "senales_B.parquet"
    ctrl = x[["ticker", "date", "cik", "mktcap", "log_mktcap", "BM", "Mom12m", "rev1m", "beta"]]
    if cacheS.exists():
        S = pd.read_parquet(cacheS)
    else:
        S = senales_B(ctrl, G, pares, fechas, VAF, sh)
        S.to_parquet(cacheS)
    S = S[[t in MB[d] for t, d in zip(S.ticker, S.date)]]
    XB = p28.limpia(S, ctrl[["ticker", "date"] + p28.CTRL], G)
    QB, HB = {}, {}
    for nom, filtro in (("TODOS", lambda t: True), ("LISTA_DARWINEX", lambda t: en_lista.get(t, False))):
        y = XB[XB.ticker.map(filtro)].copy()
        y["composite"] = y.groupby("date").composite.transform(lambda s: (s - s.mean()) / s.std(ddof=0))
        QB[nom] = y[["ticker", "date", "composite"]].merge(ctrl[["ticker", "date", "beta"]], on=["ticker", "date"], how="left")
        HB[nom] = p24.simula(A, PX, secG, QB[nom])
        print("B", nom, p28.met(mes(HB[nom])), "activos", HB[nom].activos.mean(), flush=True)

    R = {"fechas": [str(fechas[0].date()), str(fechas[-1].date())], "n_fechas": len(fechas),
         "principal": {"v4": resumen(mes(HV["TODOS"]), mes(HV["LISTA_DARWINEX"])),
                       "B": resumen(mes(HB["TODOS"]), mes(HB["LISTA_DARWINEX"]))},
         "cobertura": {"valores_panel_por_fecha": float(x.groupby("date").size().mean()),
                       "v4_activos_medios": {k: float(h.activos.mean()) for k, h in HV.items()},
                       "B_activos_medios": {k: float(h.activos.mean()) for k, h in HB.items()},
                       "tickers_en_lista": int(sum(en_lista.values())), "tickers": len(tick)}}
    for k in ("v4", "B"):
        H = HV if k == "v4" else HB
        R["principal"][k]["costes_anual"] = {b: float(h.coste.mean() * 12) for b, h in H.items()}

    # ---------- sensibilidades
    sens = {}
    for k, H in (("v4", HV), ("B", HB)):
        a, b = mes(H["TODOS"]), mes(H["LISTA_DARWINEX"])
        sens[f"{k}_sin_2012_2013"] = resumen(a.loc["2014-01":], b.loc["2014-01":])
    # deslistado -30 % para las que cayeron > 50 % en los 12 meses previos a su último precio (resto 0 %)
    A2, PX2 = A.copy(), PX.copy()
    marcadas = []
    for t in A.columns:
        s = A[t].dropna()
        if s.empty or s.index[-1] >= A.index[-1] - pd.Timedelta(days=10):
            continue
        u = s.index[-1]
        hace = s.loc[:u - pd.Timedelta(days=365)]
        if len(hace) and s.iloc[-1] / hace.iloc[-1] - 1 < -.5:
            i = A.index.get_loc(u)
            if i + 1 < len(A.index):
                A2.iat[i + 1, A.columns.get_loc(t)] = s.iloc[-1] * .7
                PX2.iat[i + 1, PX.columns.get_loc(t)] = PX[t].dropna().iloc[-1] * .7
                marcadas.append(t)
    sens["deslistado_menos30_marcadas"] = marcadas
    for k, Q, sc in (("v4", QV, sec), ("B", QB, secG)):
        h = {b: p24.simula(A2, PX2, sc, Q[b]) for b in Q}
        sens[f"{k}_deslistado_menos30"] = resumen(mes(h["TODOS"]), mes(h["LISTA_DARWINEX"]))
    # sin meses con discrepancia > 20 puntos WIKI frente a nuestros precios (escisiones y fusiones)
    hf = pd.read_parquet(ROOT / "data" / "processed" / "ext2026" / "daily_bars.parquet", columns=["ticker", "date", "close"])
    hf["t"] = hf.ticker.map(p29.norm)
    mm = lambda P: P.resample("ME").last().pct_change(fill_method=None)
    rh = mm(hf[hf.t.isin(A.columns) & (hf.date <= "2018-03-31")].pivot_table(index="date", columns="t", values="close"))
    rw = mm(A)
    dd = (rw - rh.reindex_like(rw)).abs().stack()
    malos = {(t, pd.Period(m_, "M")) for (m_, t), v in dd[dd > .2].items()}
    sens["meses_excluidos_discrepancia"] = len(malos)
    quita = lambda q: q[[(t, pd.Period(d, "M") + 1) not in malos for t, d in zip(q.ticker, q.date)]]
    for k, Q, sc in (("v4", QV, sec), ("B", QB, secG)):
        h = {b: p24.simula(A, PX, sc, quita(Q[b])) for b in Q}
        sens[f"{k}_sin_discrepancias"] = resumen(mes(h["TODOS"]), mes(h["LISTA_DARWINEX"]))
    R["sensibilidades"] = sens

    # ---------- exploratorio: Software y Farmacéuticas (método p28b)
    A.attrs["spy"] = spy
    XB2 = XB                                           # limpia ya trae beta de los controles
    ex = {}
    for nom, gr in (("Software", [p28.SW]), ("Salud_SIC_farma_y_equipos", [p28.SAL[0]])):
        for brazo, filtro in (("TODOS", lambda t: True), ("LISTA_DARWINEX", lambda t: en_lista.get(t, False))):
            ex[f"{nom}_{brazo}"] = p28b_grupo(XB2[XB2.ticker.map(filtro)], A, gr, "composite")
    R["exploratorio_p28b"] = ex

    # ---------- secundaria 2012-2021: WIKI + AlgoSeek (p24 para v4; p28.algoseek para B)
    s24 = pd.read_csv(RES / "p24_series_netas.csv", index_col=0, parse_dates=True)
    s24.index = s24.index.to_period("M") - 1          # p24 fecha = día siguiente a la señal siguiente -> mes de tenencia
    cap = {}
    orig = p24.simula
    def graba(*a, **k):
        h = orig(*a, **k)
        cap[len(cap)] = h
        return h
    p24.simula = graba
    p28.algoseek()
    p24.simula = orig
    bA = {"TODOS": mes(cap[0]), "LISTA_DARWINEX": mes(cap[1])}
    sec_ = {}
    for k, w_, a_ in (("v4", HV, {"TODOS": s24["TODOS"], "LISTA_DARWINEX": s24["LISTA_DARWINEX"]}), ("B", HB, bA)):
        T = pd.concat([mes(w_["TODOS"]), a_["TODOS"]]).sort_index()
        L = pd.concat([mes(w_["LISTA_DARWINEX"]), a_["LISTA_DARWINEX"]]).sort_index()
        T, L = T[~T.index.duplicated()], L[~L.index.duplicated()]
        sec_[k] = resumen(T, L)
    R["secundaria_2012_2021"] = sec_

    # ---------- solape / control de fuente: LISTA en WIKI frente a la v4 replicada (Yahoo, universo Darwinex)
    v4r = pd.read_parquet(ROOT / "data" / "processed" / "p28" / "bt_v4.parquet")
    v4r = mes(v4r)
    j = pd.concat([mes(HV["LISTA_DARWINEX"]).rename("w"), v4r.rename("r")], axis=1).dropna()
    R["control_fuente"] = {"corr_v4_lista_wiki_vs_v4_replica": float(j.w.corr(j.r)), "meses": len(j),
                           "sharpe_v4_replica_mismos_meses": p28.met(j.r)["sharpe"],
                           "nota": "el solape 2017 con AlgoSeek no es factible: AlgoSeek empieza en 2017-01 y las características necesitan 12 meses de historia"}

    # ---------- decisión
    v, b = R["principal"]["v4"], R["principal"]["B"]
    R["decision"] = {
        "v4_sigue_candidata": bool(v["TODOS"]["sharpe"] >= .1 and v["dif_sharpe_lista_menos_todos"] <= .3),
        "B_pasa_a_papel": bool(b["TODOS"]["sharpe"] >= .5 and b["TODOS"]["t_NW6"] >= 2 and b["dif_sharpe_lista_menos_todos"] <= .3)}
    pd.DataFrame({f"{k}_{b_}": mes(h) for k, H in (("v4", HV), ("B", HB)) for b_, h in H.items()}).to_csv(RES / "p30_series_mensuales.csv")
    (RES / "p30_resultado.json").write_text(json.dumps(R, indent=1, default=str, ensure_ascii=False))
    print(json.dumps({"principal": R["principal"], "decision": R["decision"]}, indent=1, default=str, ensure_ascii=False))


if __name__ == "__main__":
    main()
