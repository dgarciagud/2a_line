"""Piloto · paso 32: cartera multitema a igual peso (13 temas JKP) con el motor propio, sin sesgo de supervivencia.

Preregistro: results/p32_preregistro.json (congelado antes de calcular).
Tramo 1: WIKI 2012-01..2017-12 (enlace de p30). Tramo 2: AlgoSeek 2018-01..2021-11 (enlace de p4/p24),
con historia de precios previa a 2017 tomada de WIKI por CIK.
Escalera: L0 estilo JKP, L1 compuesto simple, L2 motor bruto, L3 motor neto (principal).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
PROC = ROOT / "data" / "processed" / "p32"
PROC.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "src"))
import p24_supervivencia as p24  # noqa: E402
import p28_sectorial as p28  # noqa: E402
import p30_supervivencia as p30  # noqa: E402
import p31_diagnostico as p31  # noqa: E402
import p8_sectors as p8  # noqa: E402

cv, fv, bf, v3 = p24.cv, p24.fv, p24.bf, p24.v3
REP = p24.REP
CFD = p30.CFD

# ---------------------------------------------------------------- temas (preregistro)
TEMAS = {
    "Value": {"be_me": 1, "ni_me": 1, "sale_me": 1, "ocf_me": 1, "eqpo_me": 1, "debt_me": 1},
    "Profitability": {"ni_be": 1, "ope_be": 1, "ocf_at": 1, "ebit_sale": 1},
    "Quality": {"gp_at": 1, "op_at": 1, "at_turnover": 1},
    "Profit Growth": {"niq_su": 1, "saleq_su": 1, "tax_gr1a": 1},
    "Momentum": {"ret_12_1": 1, "ret_6_1": 1, "prc_highprc_252d": 1},
    "Investment": {"at_gr1": -1, "sale_gr1": -1, "capx_gr": -1},
    "Debt Issuance": {"noa_at": -1, "debt_gr1": -1, "fnl_gr1a": -1},
    "Accruals": {"oaccruals_at": -1, "oaccruals_ni": -1, "cowc_gr1a": -1},
    "Low Leverage": {"at_be": -1, "netdebt_me": -1, "cash_at": 1},
    "Low Risk": {"beta_252d": -1, "ivol_252d": -1, "rvol_21d": -1, "rmax5_21d": -1},
    "Seasonality": {"seas_2_5an": 1, "coskew": -1},
    "Short-Term Reversal": {"ret_1_0": -1, "rskew_21d": -1},
    "Size": {"market_equity": -1, "ami_126d": 1, "dolvol_126d": -1},
}
CHARS = [c for t in TEMAS.values() for c in t]
assert len(CHARS) == 42 and len(set(CHARS)) == 42
TEMA_DE = {c: t for t, d in TEMAS.items() for c in d}
SIGNO = {c: s for d in TEMAS.values() for c, s in d.items()}

CLAVES_FOTO = [f"{n}{k}" for n in fv.I for k in (0, 1, 2)] + \
              [f"{n}{k}" for g in (fv.F, fv.Y) for n in g for k in (0, 1, 2, 3)] + ["txtq0", "txtq1"]
SNAP = ("equity", "net_income_ttm", "revenue_ttm", "op_income_ttm", "ocf_ttm", "dividends_ttm", "buybacks_ttm",
        "assets", "assets_1y", "cash", "debt_total", "debt_total_1y", "sue", "rev_accel")


# ---------------------------------------------------------------- características de precio
def chars_precio(A, PX, VOL, spy, fechas):
    base = p24.chars_precio(A, PX, VOL, spy, fechas)          # Mom12m, rev1m, High52, beta, IdioVolAHT, Coskewness, ReturnSkew, Illiquidity
    ms = fv.de_precio(A, PX, VOL, spy, fechas)[["ticker", "date", "MomSeason"]]
    r = A.pct_change(fill_method=None)
    dv = (PX * VOL).where(VOL > 0)
    C = A.values
    out = []
    for d in fechas:
        i = A.index.get_loc(d)
        w = r.iloc[i - 20:i + 1]
        top5 = np.sort(np.where(np.isfinite(w.values), w.values, -np.inf), axis=0)[-5:]
        top5 = np.where(np.isfinite(top5), top5, np.nan)
        out.append(pd.DataFrame({
            "ticker": A.columns, "date": d,
            "ret_6_1": C[i - 21] / C[i - 147] - 1 if i >= 147 else np.nan,
            "rvol_21d": w.std().where(w.notna().sum() >= 15).values,
            "rmax5_21d": np.where(w.notna().sum().values >= 15, np.nanmean(top5, axis=0), np.nan),
            "dolvol_126d": dv.iloc[max(0, i - 125):i + 1].mean().where(dv.iloc[max(0, i - 125):i + 1].notna().sum() >= 60).values}))
    x = base.merge(pd.concat(out), on=["ticker", "date"], how="left").merge(ms, on=["ticker", "date"], how="left")
    x = x.rename(columns={"Mom12m": "ret_12_1", "rev1m": "ret_1_0", "High52": "prc_highprc_252d", "beta": "beta_252d",
                          "IdioVolAHT": "ivol_252d", "Coskewness": "coskew", "ReturnSkew": "rskew_21d", "Illiquidity": "ami_126d",
                          "MomSeason": "seas_2_5an"})
    return x.replace([np.inf, -np.inf], np.nan)


# ---------------------------------------------------------------- fundamentales en bruto
def fund_bruto(pares, PX, VAF, sh):
    filas = []
    first = VAF.apply(lambda s: s.first_valid_index())
    for n_, (cik, items) in enumerate(pares.items()):
        F = bf.load_facts(int(cik)) if (CFD / f"CIK{int(cik):010d}.json").exists() else {}
        fs = sorted({d for _, ds in items for d in ds})
        fo = {r["date"]: r for r in fv._uno((str(cik), int(cik), fs))} if F else {}
        for d in fs:
            cut = d - pd.Timedelta(days=1)
            r = bf.snapshot(F, d.date()) if F else {}
            n, e = p24.acciones(int(cik), cut, sh)
            f = fo.get(d, {})
            for s, ds in items:
                if d not in ds or s not in PX.columns or pd.isna(PX.at[d, s]):
                    continue
                v = VAF[s]
                e0 = max(e, first[s]) if e is not None else None
                ve = v.loc[:e0].dropna().iloc[-1] if e0 is not None and v.loc[:e0].notna().any() else v.dropna().iloc[0]
                mc = n * v.at[d] / ve * PX.at[d, s] if n == n else np.nan
                filas.append({"ticker": s, "date": d, "cik": int(cik), "mktcap": mc,
                              **{k: r.get(k, np.nan) for k in SNAP}, **{k: f.get(k, np.nan) for k in CLAVES_FOTO}})
        if n_ % 100 == 0:
            print("  fundamentales", n_, "de", len(pares), flush=True)
    return pd.DataFrame(filas)


def chars_fund(x, sector):
    x = x.copy()
    x["sector"] = x.ticker.map(sector).fillna("Other")
    base = pd.DataFrame({"ticker": x.ticker, "date": x.date, "sector": np.where(x.sector == "Money", "Finanzas", "Otro"),
                         "acc": np.nan, "acc_1y": np.nan, "bm": np.nan})
    b = fv.de_balance(x[["ticker", "date"] + CLAVES_FOTO], base)
    x = x.merge(b, on=["ticker", "date"], how="left", validate="1:1")
    pos = lambda s: s.where(s > 0)
    me, eq, at = pos(x.mktcap), pos(x.equity), pos(x.assets)
    o = x[["ticker", "date", "cik", "mktcap", "sector"]].copy()
    o["be_me"] = x.equity / me
    o["ni_me"] = x.net_income_ttm / me
    o["sale_me"] = x.revenue_ttm / me
    o["ocf_me"] = x.ocf_ttm / me
    o["eqpo_me"] = (x.dividends_ttm.fillna(0) + x.buybacks_ttm.fillna(0)) / me
    o["debt_me"] = x.debt_total / me
    o["ni_be"] = x.net_income_ttm / eq
    o["ope_be"] = x.op_income_ttm / eq
    o["ocf_at"] = x.ocf_ttm / at
    o["ebit_sale"] = x.op_income_ttm / pos(x.revenue_ttm)
    o["gp_at"] = x.GP
    o["op_at"] = x.op_income_ttm / at
    o["at_turnover"] = x.revenue_ttm / at
    o["niq_su"], o["saleq_su"], o["tax_gr1a"] = x.sue, x.rev_accel, x.ChTax
    o["at_gr1"] = x.assets / pos(x.assets_1y) - 1
    o["sale_gr1"] = x.sale0 / pos(x.sale1) - 1
    o["capx_gr"] = x.Investment
    o["noa_at"] = x.NOA
    o["debt_gr1"] = x.debt_total / pos(x.debt_total_1y) - 1
    o["fnl_gr1a"] = x.NetDebtFinance
    o["oaccruals_at"], o["oaccruals_ni"], o["cowc_gr1a"] = x.Accruals, x.PctAcc, x.ChNWC
    o["at_be"] = x.assets / eq
    o["netdebt_me"] = (x.debt_total.fillna(0) - x.cash) / me
    o["cash_at"] = x.cash / at
    o["market_equity"] = np.log(me)
    return o.replace([np.inf, -np.inf], np.nan)


# ---------------------------------------------------------------- tramos
def tramo1():
    E = pd.read_csv(RES / "p30_enlaces.csv")
    cik_de, CADENA = p30.cik_en_fecha(E)
    tick = sorted(E.t.unique())
    A, PX, VOL, VAF, spy = p30.wiki(tick)
    me = pd.Series(A.index, A.index).groupby(A.index.to_period("M")).max()
    fechas = [pd.Timestamp(d) for d in me.values if p30.INI_S <= d <= p30.FIN_S]
    MB = p30.miembros_por_fecha(fechas)
    pares = {}
    for t in tick:
        for d in [d for d in fechas if t in MB[d] and t in A.columns]:
            pares.setdefault(cik_de(t, d), {}).setdefault(t, []).append(d)
    pares = {c: [(t, set(ds)) for t, ds in v.items()] for c, v in pares.items() if c is not None}
    sh = p30.acciones_pit(sorted(E.cik.unique()))
    cache = PROC / "fund_s1.parquet"
    if cache.exists():
        fu = pd.read_parquet(cache)
    else:
        fu = fund_bruto(pares, PX, VAF, sh)
        fu.to_parquet(cache)
    sic_t = {t: p30.sic_de(cik_de(t, fechas[-1]) or 0) for t in tick}
    sector = {t: p8.ff12(v) for t, v in sic_t.items()}
    pc = chars_precio(A, PX, VOL, spy, fechas)
    x = pc.merge(chars_fund(fu, sector), on=["ticker", "date"], how="inner")
    x = x[[np.isfinite(A.at[d, s]) and s in MB[d] for s, d in zip(x.ticker, x.date)]].reset_index(drop=True)
    dz = set(json.loads((REP / "study_2026-12-14" / "data" / "ticker_cik.json").read_text())["mapping"].values())
    en_lista = {t: any(c in dz for _, c in CADENA[t]) for t in tick}
    x["lista"] = x.ticker.map(en_lista).fillna(False)
    fin = A.index[A.index.get_indexer([pd.Timestamp("2018-01-31")], method="bfill")[0] + 1]   # cierre de ejecución tras la última tenencia
    A, PX = A.loc[:fin], PX.loc[:fin]
    return x, A, PX, sector, fechas


def tramo2():
    A2, PX2, VOL2, VAF2, spy2 = p24.precios()
    enl = pd.read_csv(RES / "p4_enlaces_secid_cik.csv").dropna(subset=["cik"])
    enl["sec"] = enl.sec_id.astype(str)
    enl["cik"] = enl.cik.astype(int)
    # historia previa de WIKI por CIK: rentabilidades hasta 2017-01-03, AlgoSeek después
    E = pd.read_csv(RES / "p30_enlaces.csv")
    tick = sorted(E.t.unique())
    A1, PX1, VOL1, _, _ = p30.wiki(tick)
    t_de_cik = {}
    for r in E.itertuples():
        if r.t in A1.columns:
            n = A1.loc["2016-01-01":"2017-01-03", r.t].notna().sum()
            if n > t_de_cik.get(int(r.cik), ("", -1))[1]:
                t_de_cik[int(r.cik)] = (r.t, n)
    spy0 = pd.read_parquet(REP / "study_v4_2026-12-15" / "data" / "adj_2005.parquet")["SPY"]
    idx = spy0.loc["2010-01-01":A2.index.max()].index
    corte = pd.Timestamp("2017-01-03")
    R = pd.DataFrame(np.nan, idx, A2.columns)
    PX = pd.DataFrame(np.nan, idx, A2.columns)
    VOL = pd.DataFrame(np.nan, idx, A2.columns)
    r2 = A2.pct_change(fill_method=None)
    unidos = 0
    for s in A2.columns:
        c = enl[enl.sec == s].sort_values("max").cik
        tw = next((t_de_cik[int(k)][0] for k in c if int(k) in t_de_cik and t_de_cik[int(k)][1] >= 200), None)
        if tw is not None:
            unidos += 1
            rw = A1[tw].pct_change(fill_method=None)
            R.loc[R.index <= corte, s] = rw.reindex(R.index[R.index <= corte]).values
            PX.loc[PX.index < corte, s] = PX1[tw].reindex(PX.index[PX.index < corte]).values
            VOL.loc[VOL.index < corte, s] = VOL1[tw].reindex(VOL.index[VOL.index < corte]).values
        R.loc[R.index > corte, s] = r2[s].reindex(R.index[R.index > corte]).values
        PX.loc[PX.index >= corte, s] = PX2[s].reindex(PX.index[PX.index >= corte]).values
        VOL.loc[VOL.index >= corte, s] = VOL2[s].reindex(VOL.index[VOL.index >= corte]).values
    # niveles: producto acumulado; NaN donde no hay precio
    A = (1 + R.fillna(0)).cumprod().where(PX.notna())
    spy = spy0.reindex(idx)
    assert spy.notna().all()
    print("tramo 2: sec_id con historia WIKI unida", unidos, "de", A2.shape[1], flush=True)
    me = pd.Series(A2.index, A2.index).groupby(A2.index.to_period("M")).max()
    fechas = [pd.Timestamp(d) for d in me.values if pd.Timestamp("2018-01-01") <= d <= pd.Timestamp("2021-11-30")]
    pares = {}
    for r in enl.itertuples():
        if r.sec not in A2.columns:
            continue
        ds = {d for d in fechas if np.isfinite(A2.at[d, r.sec]) and p24.vale(r.sec, r.cik, d)}
        if ds:
            pares.setdefault(r.cik, []).append((r.sec, ds))
    sh = p30.acciones_pit(sorted(enl.cik.unique()))
    cache = PROC / "fund_s2.parquet"
    if cache.exists():
        fu = pd.read_parquet(cache)
    else:
        fu = fund_bruto(pares, PX2, VAF2, sh)
        fu.to_parquet(cache)
    assert not fu.duplicated(["ticker", "date"]).any()
    secmap = p8.sectors()
    secmap.index = secmap.index.astype(str)
    sector = secmap.to_dict()
    pc = chars_precio(A, PX, VOL, spy, fechas)
    x = pc.merge(chars_fund(fu, sector), on=["ticker", "date"], how="inner")
    x = x[[np.isfinite(A2.at[d, s]) for s, d in zip(x.ticker, x.date)]].reset_index(drop=True)
    dz = set(json.loads((REP / "study_2026-12-14" / "data" / "ticker_cik.json").read_text())["mapping"].values())
    x["lista"] = x.cik.isin(dz)
    return x, A, PX, sector, fechas


# ---------------------------------------------------------------- puntuación (preregistro)
def rank_gauss(s):
    return pd.Series(stats.norm.ppf(s.rank(pct=True).clip(.001, .999)), index=s.index)


def estd(s, by):
    return s.groupby(by).transform(lambda v: (v - v.mean()) / v.std(ddof=0))


def puntua(x):
    x = x.reset_index(drop=True)
    Z = pd.DataFrame(index=x.index)
    for c in CHARS:
        g = x.groupby("date")[c]
        w = x[c].clip(g.transform(lambda v: v.quantile(.01)), g.transform(lambda v: v.quantile(.99)))
        z = w.groupby(x.date).transform(rank_gauss).where(x[c].notna())
        z = z - z.groupby([x.date, x.sector]).transform("mean")
        Z[c] = SIGNO[c] * z
    T = pd.DataFrame(index=x.index)
    for t, d in TEMAS.items():
        cs = list(d)
        m = Z[cs].mean(axis=1).where(Z[cs].notna().sum(axis=1) >= int(np.ceil(len(cs) / 2)))
        T[t] = estd(m, x.date)
    comp = T.mean(axis=1).where(T.notna().sum(axis=1) >= 7)
    o = x[["ticker", "date", "sector", "mktcap", "lista"] + CHARS].copy()
    o["composite"] = estd(comp, x.date)
    o["beta"] = o.beta_252d
    return o, T


# ---------------------------------------------------------------- escalera
def periodos(A, fechas):
    pos = A.index.get_indexer(fechas) + 1
    V = A.ffill().values
    out = []
    for k, d in enumerate(fechas):
        i = pos[k]
        j = pos[k + 1] if k + 1 < len(pos) else len(A) - 1
        if j <= i:
            break
        out.append((d, i, j, np.nan_to_num(V[j] / V[i] - 1), np.isfinite(A.values[i - 1]) & np.isfinite(A.values[i])))
    return out


def L0(q, A, fechas):
    """Terciles por característica, ponderados por capitalización con tope p80; tema = media; multitema = media. Escala bruto 1."""
    col = {c: i for i, c in enumerate(A.columns)}
    g = dict(list(q.groupby("date")))
    filas = {}
    for d, i, j, r, act in periodos(A, fechas):
        x = g[d]
        ix = x.ticker.map(col).values
        ok = act[ix]
        x, rr = x[ok], r[ix[ok]]
        me = x.mktcap.clip(upper=x.mktcap.quantile(.8)).values
        f = {}
        for c in CHARS:
            s = SIGNO[c] * x[c].values
            m = np.isfinite(s) & np.isfinite(me) & (me > 0)
            if m.sum() < 30:
                continue
            lo, hi = np.quantile(s[m], [1 / 3, 2 / 3])
            H, L = m & (s >= hi), m & (s <= lo)
            f[c] = .5 * (rr[H] @ me[H] / me[H].sum() - rr[L] @ me[L] / me[L].sum())
        filas[pd.Period(d, "M") + 1] = f
    F = pd.DataFrame(filas).T
    T = pd.DataFrame({t: F[[c for c in d if c in F]].mean(axis=1) for t, d in TEMAS.items()})
    return T.mean(axis=1), T


def L1(q, A, fechas):
    col = {c: i for i, c in enumerate(A.columns)}
    g = dict(list(q.groupby("date")))
    out = {}
    for d, i, j, r, act in periodos(A, fechas):
        x = g[d].dropna(subset=["composite"])
        ix = x.ticker.map(col).values
        ok = act[ix]
        x, rr = x[ok], r[ix[ok]]
        o = x.composite.rank(method="first").values
        n = len(o)
        out[pd.Period(d, "M") + 1] = .5 * (rr[o > n - 100].mean() - rr[o <= 100].mean())
    return pd.Series(out)


def simula(A, PX, sec, p, bps_fijo=6):
    """p24.simula con el diferencial fijo como parámetro (6 pb principal; 3 pb sensibilidad)."""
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
        for qq in np.unique(sec):
            mm = sec == qq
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
        bps = np.clip(.02 / PX.values[i] * 1e4 + bps_fijo, None, 40)
        bps = np.where(np.isfinite(bps), bps, 40)
        r = np.nan_to_num(V[j] / V[i] - 1)
        bruto, coste = float(new @ r), float(np.abs(dw) @ bps / 1e4)
        neto = bruto - coste
        H.append(dict(senal=d, bruto=bruto, coste=coste, neto=neto, rotacion=np.abs(dw).sum() / 2, gross=np.abs(new).sum(),
                      largos=int((new > 0).sum()), cortos=int((new < 0).sum()), beta=float(new @ b),
                      max_sector=max(abs(new[sec == qq].sum()) for qq in np.unique(sec))))
        W = new * (1 + r) / (1 + neto)
    h = pd.DataFrame(H)
    h.index = pd.DatetimeIndex(h.senal).to_period("M") + 1
    return h


def escalera(q, A, PX, sector, fechas):
    sec = np.array([sector.get(t, "Other") for t in A.columns], dtype=object)
    sec = np.where(pd.isna(sec), "Other", sec).astype(str)
    l0, T0 = L0(q, A, fechas)
    l1 = L1(q, A, fechas)
    p = q[["ticker", "date", "composite", "beta"]].dropna(subset=["composite"])
    h6 = simula(A, PX, sec, p, 6)
    h3 = simula(A, PX, sec, p, 3)
    S = pd.DataFrame({"L0": l0, "L1": l1, "L2": h6.bruto, "L3": h6.neto, "L3_3pb": h3.neto})
    return S, T0, h6


def met(s):
    return p28.met(s.dropna())


def main():
    R = {"preregistro": "results/p32_preregistro.json"}
    seg = {}
    for nom, f in (("tramo1_WIKI", tramo1), ("tramo2_AlgoSeek", tramo2)):
        x, A, PX, sector, fechas = f()
        print(nom, "filas", len(x), "valores medios por fecha", round(x.groupby("date").size().mean(), 1), flush=True)
        cob = x[CHARS].notna().mean().round(3).to_dict()
        R.setdefault("cobertura_caracteristicas", {})[nom] = cob
        seg[nom] = {}
        for brazo, filtro in (("TODOS", None), ("LISTA_DARWINEX", "lista")):
            xx = x if filtro is None else x[x.lista]
            q, T = puntua(xx)
            if brazo == "TODOS":
                R.setdefault("temas_disponibles_media", {})[nom] = float(T.notna().sum(axis=1).mean())
                R.setdefault("composite_cobertura", {})[nom] = float(q.composite.notna().mean())
            S, T0, h = escalera(q, A, PX, sector, fechas)
            seg[nom][brazo] = (S, T0, h)
            print(nom, brazo, {k: round(met(S[k])["sharpe"], 2) for k in S}, flush=True)

    # ---------- series unidas
    U = {b: pd.concat([seg["tramo1_WIKI"][b][0], seg["tramo2_AlgoSeek"][b][0]]).sort_index() for b in ("TODOS", "LISTA_DARWINEX")}
    for b in U:
        assert not U[b].index.duplicated().any()
    TT = pd.concat([seg["tramo1_WIKI"]["TODOS"][1], seg["tramo2_AlgoSeek"]["TODOS"][1]]).sort_index()
    HH = pd.concat([seg["tramo1_WIKI"]["TODOS"][2], seg["tramo2_AlgoSeek"]["TODOS"][2]]).sort_index()
    S = U["TODOS"]
    R["principal_TODOS"] = {k: met(S[k]) for k in S}
    R["LISTA_DARWINEX"] = {k: met(U["LISTA_DARWINEX"][k]) for k in S}
    j = pd.concat([S.L3.rename("t"), U["LISTA_DARWINEX"].L3.rename("l")], axis=1).dropna()
    R["L3_lista_menos_todos"] = {"dif_sharpe": met(j.l)["sharpe"] - met(j.t)["sharpe"], "corr": float(j.t.corr(j.l)), "meses": len(j)}
    R["motor"] = {"rotacion_mensual": float(HH.rotacion.mean()), "coste_anual": float(HH.coste.mean() * 12),
                  "gross_medio": float(HH.gross.mean()), "beta_max_abs": float(HH.beta.abs().max()),
                  "largos_min": int(HH.largos.min()), "cortos_min": int(HH.cortos.min()), "max_sector": float(HH.max_sector.max())}
    R["subperiodos_TODOS"] = {"2012_2017_WIKI": {k: met(seg["tramo1_WIKI"]["TODOS"][0][k]) for k in S},
                              "2018_2021_AlgoSeek": {k: met(seg["tramo2_AlgoSeek"]["TODOS"][0][k]) for k in S}}
    R["sin_2012_2013_TODOS"] = {k: met(S[k][S.index >= pd.Period("2014-01", "M")]) for k in S}
    R["temas_L0_TODOS"] = {t: met(TT[t]) for t in TT}

    # ---------- validación de aproximaciones frente a JKP (media de mega y large)
    GJ, tema = p31.jkp()
    X = GJ["mega_large_media"]
    JT = pd.DataFrame({t: X[[c for c in X if tema.get(c) == t]].mean(axis=1) for t in sorted(set(tema.values()))})
    jm = JT.mean(axis=1)
    k = pd.concat([S.L0.rename("p32"), jm.rename("jkp")], axis=1).dropna()
    R["validacion_JKP"] = {"corr_L0_multitema": float(k.p32.corr(k.jkp)), "meses": len(k),
                           "sharpe_JKP_mismos_meses": met(k.jkp)["sharpe"], "sharpe_L0_mismos_meses": met(k.p32)["sharpe"],
                           "corr_por_tema": {t: float(pd.concat([TT[t], JT[t]], axis=1).dropna().corr().iloc[0, 1]) for t in TT if t in JT},
                           "aproximaciones_validas": bool(k.p32.corr(k.jkp) >= .5)}
    # ---------- comparación descriptiva con v4 (p30)
    v4 = json.loads((RES / "p30_resultado.json").read_text())["secundaria_2012_2021"]["v4"]
    R["comparacion_v4_p30"] = {"v4_TODOS_sharpe": v4["TODOS"]["sharpe"], "v4_LISTA_sharpe": v4["LISTA_DARWINEX"]["sharpe"]}

    # ---------- decisión
    sh = R["principal_TODOS"]["L3"]["sharpe"]
    dif = R["L3_lista_menos_todos"]["dif_sharpe"]
    R["decision"] = "COMPONENTE_CANDIDATO" if (sh >= .30 and dif <= .30) else ("DESCARTADO" if sh < .10 else "INCONCLUSO")

    pd.concat({b: U[b] for b in U}, axis=1).to_csv(RES / "p32_series_mensuales.csv")
    TT.to_csv(RES / "p32_temas_L0.csv")
    (RES / "p32_resultado.json").write_text(json.dumps(R, indent=1, default=str, ensure_ascii=False))
    print(json.dumps({k: R[k] for k in ("principal_TODOS", "L3_lista_menos_todos", "validacion_JKP", "decision")}, indent=1, default=str, ensure_ascii=False))


if __name__ == "__main__":
    main()
