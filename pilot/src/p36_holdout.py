"""Piloto · paso 36: holdout 2022-2026 de la regla R1 (p35) y de p32.

Etapas:
  descarga    -> precios diarios de Yahoo (cierre ajustado por splits, ajustado total, volumen, splits, dividendos), 2009-2026
  panel       -> 42 características para señales 2019-01..2026-10 (solo señales)
  validacion  -> solapamiento 2019-2021 con las fuentes del piloto (rentabilidades ya vistas)
  holdout     -> solo tras "Lanzar p36"
Preregistro: results/p36_preregistro.json.
Fuente de precios: API pública de gráficos de Yahoo Finance, con un nombre de cliente genérico. Sin empresas deslistadas.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
YD = ROOT / "data" / "raw" / "yahoo"
PROC = ROOT / "data" / "processed" / "p36"
YD.mkdir(parents=True, exist_ok=True)
PROC.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "src"))
import p32_multitema as p32  # noqa: E402
import p33_rotacion as p33  # noqa: E402
import p35_walkforward as p35  # noqa: E402

p30, p8, p28 = p32.p30, p32.p8, p32.p28
MEMB = ROOT / "data" / "processed" / "ext2026" / "membership_monthly.parquet"
INI_PANEL, FIN_SENAL = pd.Timestamp("2018-12-01"), pd.Timestamp("2026-10-31")
INI_HOLDOUT_SENAL = pd.Timestamp("2021-12-01")   # tenencia desde 2022-01
UA = {"User-Agent": "Mozilla/5.0 (research client)"}


# ---------------------------------------------------------------- descarga
def miembros():
    M = pd.read_parquet(MEMB)
    return M[(M.fecha >= INI_PANEL)].copy()


def baja(t):
    f = YD / f"{t}.parquet"
    if f.exists():
        return "ya"
    url = (f"https://query2.finance.yahoo.com/v8/finance/chart/{t}?period1=1230768000&period2=1798761600"
           "&interval=1d&events=div%7Csplit&includeAdjustedClose=true")
    for k in range(4):
        try:
            r = requests.get(url, headers=UA, timeout=60)
            if r.status_code == 404:
                return "404"
            if r.status_code == 200:
                break
        except requests.RequestException:
            pass
        time.sleep(5 * (k + 1))
    else:
        return "fallo"
    res = r.json()["chart"]["result"][0]
    q = res["indicators"]["quote"][0]
    d = pd.DataFrame({"date": pd.to_datetime(res["timestamp"], unit="s").normalize(), "close": q["close"],
                      "volume": q["volume"], "adjclose": res["indicators"]["adjclose"][0]["adjclose"]})
    ev = res.get("events", {})
    sp = pd.DataFrame([{"date": pd.to_datetime(v["date"], unit="s").normalize(), "ratio": v["numerator"] / v["denominator"]}
                       for v in ev.get("splits", {}).values()])
    dv = pd.DataFrame([{"date": pd.to_datetime(v["date"], unit="s").normalize(), "div": v["amount"]}
                       for v in ev.get("dividends", {}).values()])
    d = d.merge(sp, on="date", how="left") if len(sp) else d.assign(ratio=np.nan)
    d = d.merge(dv.groupby("date", as_index=False)["div"].sum(), on="date", how="left") if len(dv) else d.assign(div=np.nan)
    d.drop_duplicates("date", keep="last").to_parquet(f)
    return "ok"


def descarga():
    tick = sorted(set(miembros().ticker.dropna()) | {"SPY"})
    est = {}
    for i, t in enumerate(tick):
        e = baja(t)
        est[t] = e
        if e not in ("ya",):
            time.sleep(.6)
        if i % 50 == 0:
            print(i, "de", len(tick), t, e, flush=True)
    pd.Series(est).to_csv(RES / "p36_descarga_yahoo.csv")
    print(pd.Series(est).value_counts())


# ---------------------------------------------------------------- precios
def precios():
    """A = nivel de rentabilidad total, PX y VOL brutos (sin ajustar), VAF = factor de split acumulado (crece con cada split)."""
    fs = sorted(YD.glob("*.parquet"))
    D = {f.stem: pd.read_parquet(f).set_index("date") for f in fs}
    spy = D.pop("SPY")
    idx = spy.index[(spy.index >= "2009-01-01") & spy.adjclose.notna()]
    piv = lambda c: pd.DataFrame({t: d[c] for t, d in D.items()}).reindex(idx)  # noqa: E731
    A, C, V, R = piv("adjclose"), piv("close"), piv("volume"), piv("ratio")
    VAF = R.fillna(1.0).where(R.fillna(1.0) > 0, 1.0).cumprod()
    fin = VAF.iloc[-1]
    PX = C * fin / VAF            # el cierre de Yahoo viene ajustado por splits posteriores: se deshace
    VOL = V * VAF / fin
    A, PX, VOL = A.where(C.notna()), PX.where(C.notna()), VOL.where(C.notna())
    VAF = VAF.where(C.notna())
    return A, PX, VOL, VAF, spy.adjclose.reindex(idx)


# ---------------------------------------------------------------- panel
def panel(ini=INI_PANEL, fin=FIN_SENAL):
    cache = PROC / f"panel_{ini:%Y%m}_{fin:%Y%m}.parquet"
    A, PX, VOL, VAF, spy = precios()
    me = pd.Series(A.index, A.index).groupby(A.index.to_period("M")).max()
    fechas = [pd.Timestamp(d) for d in me.values if ini <= d <= fin]
    M = miembros()
    M["p"] = M.fecha.dt.to_period("M")
    M = M.dropna(subset=["ticker", "cik"])
    M["cik"] = M.cik.astype(int)
    MB = {d: M[M.p == pd.Period(d, "M")] for d in fechas}
    if cache.exists():
        x = pd.read_parquet(cache)
        sector = json.loads((PROC / "sector.json").read_text())
        return x, A, PX, sector, fechas
    pares = {}
    for d, m in MB.items():
        for r in m.itertuples():
            if r.ticker in A.columns and np.isfinite(A.at[d, r.ticker]):
                pares.setdefault(r.cik, {}).setdefault(r.ticker, set()).add(d)
    pares = {c: [(t, ds) for t, ds in v.items()] for c, v in pares.items()}
    sh = p30.acciones_pit(sorted(pares))
    fu = p32.fund_bruto(pares, PX, VAF, sh)
    cik_t = M.drop_duplicates("ticker", keep="last").set_index("ticker").cik.to_dict()
    sector = {t: p8.ff12(p30.sic_de(int(c))) for t, c in cik_t.items()}
    pc = p32.chars_precio(A, PX, VOL, spy, fechas)
    x = pc.merge(p32.chars_fund(fu, sector), on=["ticker", "date"], how="inner")
    dz = set(json.loads((p32.REP / "study_2026-12-14" / "data" / "ticker_cik.json").read_text())["mapping"].values())
    x["lista"] = x.cik.isin(dz)
    x.to_parquet(cache)
    (PROC / "sector.json").write_text(json.dumps(sector))
    cob = {"filas": len(x), "fechas": len(fechas), "por_fecha_media": float(x.groupby("date").size().mean()),
           "miembros_por_fecha_media": float(np.mean([len(m) for m in MB.values()])),
           "cobertura_caracteristicas": x[p32.CHARS].notna().mean().round(3).to_dict()}
    (RES / "p36_cobertura_panel.json").write_text(json.dumps(cob, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in cob.items() if k != "cobertura_caracteristicas"}))
    return x, A, PX, sector, fechas


def recorta(x, A, PX, fechas, ini, fin):
    """Submuestra de señales [ini, fin] y precios hasta el cierre de ejecución tras la última tenencia."""
    f = [d for d in fechas if ini <= d <= fin]
    x = x[(x.date >= ini) & (x.date <= fin)].reset_index(drop=True)
    sig = A.index[A.index > f[-1]]
    me = pd.Series(sig, sig).groupby(sig.to_period("M")).max()
    ult = me.iloc[0]                          # último día de la última tenencia
    cierre = A.index[A.index.get_loc(ult) + 1] if A.index.get_loc(ult) + 1 < len(A) else ult
    return x, A.loc[:cierre], PX.loc[:cierre], f


def carteras_L0(x, A, fechas):
    q, _ = p32.puntua(x)
    col = {c: i for i, c in enumerate(A.columns)}
    g = dict(list(q.groupby("date")))
    filas = {}
    for d, i, j, r, act in p32.periodos(A, fechas):
        xx = g[d]
        ix = xx.ticker.map(col).values
        ok = act[ix]
        xx, rr = xx[ok], r[ix[ok]]
        mc = xx.mktcap.clip(upper=xx.mktcap.quantile(.8)).values
        fr = {}
        for c in p32.CHARS:
            s = p32.SIGNO[c] * xx[c].values
            m = np.isfinite(s) & np.isfinite(mc) & (mc > 0)
            if m.sum() < 30:
                continue
            lo, hi = np.quantile(s[m], [1 / 3, 2 / 3])
            H, L = m & (s >= hi), m & (s <= lo)
            fr[c] = .5 * (rr[H] @ mc[H] / mc[H].sum() - rr[L] @ mc[L] / mc[L].sum())
        filas[pd.Period(d, "M") + 1] = fr
    return pd.DataFrame(filas).T


def sec_array(sector, A):
    s = np.array([sector.get(t, "Other") for t in A.columns], dtype=object)
    return np.where(pd.isna(s), "Other", s).astype(str)


# ---------------------------------------------------------------- validación (2019-2021, ya visto)
def validacion():
    x, A, PX, sector, fechas = panel()
    xv, Av, PXv, fv_ = recorta(x, A, PX, fechas, pd.Timestamp("2018-12-01"), pd.Timestamp("2021-11-30"))
    Fy = carteras_L0(xv, Av, fv_)
    F0 = p35.carteras_caracteristica()
    com = Fy.index.intersection(F0.index)
    corr = {c: float(Fy.loc[com, c].corr(F0.loc[com, c])) for c in p32.CHARS}
    out = {"meses_comunes": len(com), "corr_L0_por_caracteristica": corr, "corr_L0_mediana": float(np.median(list(corr.values()))),
           "corr_multitema_L0": float(Fy.loc[com].mean(axis=1).corr(F0.loc[com].mean(axis=1)))}
    sec = sec_array(sector, Av)
    for brazo in ("TODOS", "LISTA_DARWINEX"):
        xx = (xv if brazo == "TODOS" else xv[xv.lista]).reset_index(drop=True)
        q, _ = p32.puntua(xx)
        h = p33.simula(Av, PXv, sec, q[["ticker", "date", "composite", "beta"]].dropna(subset=["composite"]))
        p32s = pd.read_csv(RES / "p35_series_netas.csv", index_col=0)
        p32s.index = pd.PeriodIndex(p32s.index, freq="M")
        ref = p32s[f"{brazo}_R0"].reindex(h.index)
        out[f"L3_R0_{brazo}"] = {"yahoo": p28.met(h.neto), "piloto_mismos_meses": p28.met(ref.dropna()),
                                 "corr_mensual": float(h.neto.corr(ref))}
    (RES / "p36_validacion_fuente.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=str))
    print(json.dumps({k: v for k, v in out.items() if k != "corr_L0_por_caracteristica"}, indent=1, default=str))


# ---------------------------------------------------------------- holdout (solo tras "Lanzar p36")
def holdout():
    pre = json.loads((RES / "p36_preregistro.json").read_text())
    tau = pre["parametros"]["tau"]
    x, A, PX, sector, fechas = panel()
    xh, Ah, PXh, fh = recorta(x, A, PX, fechas, INI_HOLDOUT_SENAL, FIN_SENAL)
    F0 = p35.carteras_caracteristica()
    Fh = carteras_L0(xh, Ah, fh)
    Fh.to_csv(RES / "p36_caracteristicas_L0_holdout.csv")
    F = pd.concat([F0, Fh[~Fh.index.isin(F0.index)]]).sort_index()   # walk-forward: cada enero ve lo realizado hasta diciembre
    J = p35.jkp()
    sel = {y: {t: w.idxmax() for t, w in p35.pesos("R1", F, J, tau, pd.Period(f"{y}-01", "M")).items()} for y in range(2022, 2027)}
    assert sel[2022] == pre["hechos_previos"]["seleccion_R1_2022"], "la selección de 2022 no coincide con la congelada"
    R = {"preregistro": "results/p36_preregistro.json", "seleccion_R1": sel, "L3": {}, "L0_bruto": {}}
    sec = sec_array(sector, Ah)
    H = {}
    for brazo in ("TODOS", "LISTA_DARWINEX"):
        xx = (xh if brazo == "TODOS" else xh[xh.lista]).reset_index(drop=True)
        Z = p35.zchars(xx)
        for r in ("R0", "R1", "R1_CONGELADA"):
            if r == "R1_CONGELADA":
                Ff = F[F.index <= pd.Period("2021-12", "M")]
                p = p35.compuesto(xx.assign(date=xx.date), Z, "R1", Ff, J, tau)  # pesos con datos hasta 2021: los de 2022 todo el periodo
            else:
                p = p35.compuesto(xx, Z, r, F, J, tau)
            h = p33.simula(Ah, PXh, sec, p.dropna(subset=["composite"]))
            H[(brazo, r)] = h
            print(brazo, r, "neto", round(p28.met(h.neto)["sharpe"], 2), flush=True)
    for (brazo, r), h in H.items():
        e = {"neto": p28.met(h.neto), "bruto": p28.met(h.bruto), "rotacion": float(h.rotacion.mean()),
             "coste_anual": float(h.coste.mean() * 12), "por_anio_neto_pct": (h.neto.groupby(h.index.year).sum() * 100).round(2).to_dict()}
        if r != "R0":
            d = (h.neto - H[(brazo, "R0")].neto).dropna()
            e["dif_vs_R0"] = {"sharpe": e["neto"]["sharpe"] - p28.met(H[(brazo, "R0")].neto)["sharpe"],
                              "ret_anual": float(d.mean() * 12), "t_NW6": float(p28.nw_t(d.values))}
        R["L3"].setdefault(brazo, {})[r] = e
    L0 = pd.DataFrame({r: p35.L0_regla(r, F, J, tau) for r in ("R0", "R1")})
    L0 = L0[L0.index >= pd.Period("2022-01", "M")]
    R["L0_bruto"] = {r: p28.met(L0[r]) for r in L0}
    s1, s0 = R["L3"]["TODOS"]["R1"]["neto"]["sharpe"], R["L3"]["TODOS"]["R0"]["neto"]["sharpe"]
    R["decision_R1"] = "CONFIRMADA" if (s1 >= .30 and s1 > s0) else "NO_CONFIRMADA"
    R["decision_p32"] = "CONFIRMADA" if s0 >= .20 else "NO_CONFIRMADA"
    pd.DataFrame({f"{b}_{r}": h.neto for (b, r), h in H.items()}).to_csv(RES / "p36_series_netas.csv")
    (RES / "p36_resultado.json").write_text(json.dumps(R, indent=1, ensure_ascii=False, default=str))
    print("R1", R["decision_R1"], round(s1, 3), "| p32", R["decision_p32"], round(s0, 3))


if __name__ == "__main__":
    {"descarga": descarga, "panel": panel, "validacion": validacion, "holdout": holdout}[sys.argv[1]]()
