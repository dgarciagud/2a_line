"""Piloto · paso 39: escalera de modelos de la fase 4 de la sublínea 2.A con los 13 compuestos (temas) como entradas.

Un único modelo por año: entradas = 13 puntuaciones de tema de p32; objetivo = rango transversal de la rentabilidad del
mes siguiente; pesos 1/N(t). Walk-forward anual con ventana creciente (mínimo 5 años) y 1 mes de purga.
Escalera: M0 promedio (p32) -> M1 FM-Lewellen -> M2 OLS agrupada ponderada -> M3 ridge -> M4 LightGBM.
Panel: WIKI 2012-2017, AlgoSeek 2018-2021 (p32) y Yahoo 2021-12..2026-10 (p36).
Etapas: construir (panel y rentabilidades futuras guardadas, sin ajustar modelos) | backtest (tras "Lanzar p39").
Preregistro: results/p39_preregistro.json.
"""
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
PROC = ROOT / "data" / "processed" / "p39"
FFD = ROOT / "data" / "raw" / "ff_2026"
PROC.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT.parent / "src"))
import p32_multitema as p32  # noqa: E402
import p33_rotacion as p33  # noqa: E402
import p36_holdout as p36  # noqa: E402
from common import pbo_cscv  # noqa: E402

p28 = p32.p28
TEMAS = list(p32.TEMAS)
SEED = 20261222
PRIMER_ANIO, ULTIMO = 2017, pd.Period("2026-11", "M")
PURGA = 1                    # meses entre el último mes de entrenamiento disponible y la prueba
MIN_MESES_TR = 57          # ~5 años: 2012-02..2016-10 en el primer año de prueba (2017)
ALPHAS = [0.1, 1, 10, 100, 1000, 10000]
LGB = dict(n_estimators=300, learning_rate=0.03, num_leaves=15, max_depth=4, min_child_samples=500,
           subsample=0.8, subsample_freq=1, colsample_bytree=1.0, reg_lambda=1.0, random_state=SEED, verbose=-1)
MODELOS = ("M0", "M1", "M2", "M3", "M4")
N_PRUEBAS_MUESTRA = 19       # V0-V6 (p33), C1-C3 (p34), R1-R5 (p35), M1-M4 (p39)


# ---------------------------------------------------------------- panel
def segmentos():
    x, A, PX, sector, f = p32.tramo1()
    yield "tramo1_WIKI", x, A, PX, sector, f
    x, A, PX, sector, f = p32.tramo2()
    yield "tramo2_AlgoSeek", x, A, PX, sector, f
    x, A, PX, sector, f = p36.panel()
    xh, Ah, PXh, fh = p36.recorta(x, A, PX, f, p36.INI_HOLDOUT_SENAL, p36.FIN_SENAL)
    yield "tramo3_Yahoo", xh, Ah, PXh, sector, fh


def filas(nom, x, A, fechas):
    """Temas, compuesto (M0) y rentabilidad del mes siguiente, una fila por acción y fecha de señal."""
    x = x.reset_index(drop=True)
    q, T = p32.puntua(x)
    o = q[["ticker", "date", "composite", "beta", "lista"]].copy()
    o[TEMAS] = T[TEMAS].values
    col = {c: i for i, c in enumerate(A.columns)}
    rr = {}
    for d, i, j, r, act in p32.periodos(A, fechas):
        rr[d] = (r, act)
    ix = o.ticker.map(col).values
    o["ret"] = [rr[d][0][k] if d in rr and rr[d][1][k] else np.nan for d, k in zip(o.date, ix)]
    o["hold"] = o.date.dt.to_period("M") + 1
    o["seg"] = nom
    return o


def construir():
    out = {}
    for nom, x, A, PX, sector, f in segmentos():
        P = filas(nom, x, A, f)
        PL = filas(nom, x[x.lista], A, f)
        P.to_parquet(PROC / f"P_{nom}.parquet")
        PL.to_parquet(PROC / f"PL_{nom}.parquet")
        out[nom] = {"filas": len(P), "fechas": int(P.date.nunique()), "con_compuesto": float(P.composite.notna().mean()),
                    "con_ret": float(P.ret.notna().mean()), "filas_lista": len(PL),
                    "primera_tenencia": str(P.hold.min()), "ultima_tenencia": str(P.hold.max())}
        print(nom, out[nom], flush=True)
    P = cargar("P")
    C = P.groupby("date")[TEMAS].corr().groupby(level=1).mean().loc[TEMAS, TEMAS]
    out["corr_media_entre_temas"] = C.round(2).to_dict()
    out["corr_media_fuera_diagonal"] = float(C.values[np.triu_indices(13, 1)].mean())
    out["cobertura_temas"] = P[TEMAS].notna().mean().round(3).to_dict()
    (RES / "p39_hechos_previos.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=str))


def cargar(pref):
    return pd.concat([pd.read_parquet(PROC / f"{pref}_{n}.parquet") for n in ("tramo1_WIKI", "tramo2_AlgoSeek", "tramo3_Yahoo")],
                     ignore_index=True)


# ---------------------------------------------------------------- modelos
def objetivo(P):
    ok = P.ret.notna() & P.composite.notna()
    y = P.ret.where(ok).groupby(P.date).rank(pct=True) - .5
    w = 1 / ok.groupby(P.date).transform("sum")
    return y, w.where(ok), ok


def X_lineal(D):
    return np.column_stack([np.ones(len(D)), D[TEMAS].fillna(0).values])


def ic_por_fecha(D, pred):
    m = D.ret.notna() & pd.notna(pred)
    return pd.DataFrame({"p": pred, "r": D.ret, "h": D.hold})[m].groupby("h").apply(lambda g: g.p.corr(g.r, method="spearman"))


def ajusta(modelo, Tr, y, w, alpha=None):
    if modelo == "M1":
        bs = []
        for _, g in Tr.groupby("date"):
            yy = y.loc[g.index]
            bs.append(np.linalg.lstsq(X_lineal(g), yy.values, rcond=None)[0])
        b = np.mean(bs, axis=0)
        return lambda D: X_lineal(D) @ b, {"coef": b[1:].tolist()}
    if modelo == "M2":
        X, sw = X_lineal(Tr), np.sqrt(w.values)
        b = np.linalg.lstsq(X * sw[:, None], y.values * sw, rcond=None)[0]
        return lambda D: X_lineal(D) @ b, {"coef": b[1:].tolist()}
    if modelo == "M3":
        from sklearn.linear_model import Ridge
        r = Ridge(alpha=alpha).fit(Tr[TEMAS].fillna(0).values, y.values, sample_weight=w.values)
        return lambda D: r.predict(D[TEMAS].fillna(0).values), {"coef": r.coef_.tolist(), "alpha": alpha}
    if modelo == "M4":
        import lightgbm as lgb
        g = lgb.LGBMRegressor(**LGB).fit(Tr[TEMAS].values, y.values, sample_weight=w.values)
        return lambda D: g.predict(D[TEMAS].values), {"modelo": g}
    raise ValueError(modelo)


def elige_alpha(Tr, y, w, quitar=()):
    """Validación interna: los 24 últimos meses del entrenamiento; alpha con mayor IC medio."""
    hs = sorted(Tr.hold.unique())
    val = Tr.hold.isin(hs[-24:])
    feats = [t for t in TEMAS if t not in quitar]
    from sklearn.linear_model import Ridge
    best = None
    for a in ALPHAS:
        r = Ridge(alpha=a).fit(Tr.loc[~val, feats].fillna(0).values, y[~val].values, sample_weight=w[~val].values)
        p = pd.Series(r.predict(Tr.loc[val, feats].fillna(0).values), index=Tr.index[val])
        ic = ic_por_fecha(Tr[val], p).mean()
        if best is None or ic > best[1]:
            best = (a, ic)
    return best[0]


def walk_forward(P, PL, ventana=None, quitar=(), modelos=("M1", "M2", "M3", "M4")):
    """Predicciones fuera de muestra (tenencias 2017-01..2026-11) para TODOS (P) y LISTA (PL)."""
    y, w, ok = objetivo(P)
    pred = {m: pd.Series(np.nan, index=P.index) for m in modelos}
    predL = {m: pd.Series(np.nan, index=PL.index) for m in modelos}
    info = {m: {} for m in modelos}
    Pq, PLq = P.copy(), PL.copy()
    if quitar:
        Pq[list(quitar)], PLq[list(quitar)] = 0.0, 0.0
    for Y in range(PRIMER_ANIO, ULTIMO.year + 1):
        fin_tr = pd.Period(f"{Y - 1}-12", "M") - 1 - PURGA   # en la señal de diciembre Y-1 se conocen tenencias <= noviembre; purga 1 -> octubre
        tr = ok & (P.hold <= fin_tr)
        if ventana:
            tr &= P.hold > fin_tr - ventana
        assert ventana or P.hold[tr].nunique() >= MIN_MESES_TR, "entrenamiento demasiado corto"
        te = (P.hold >= pd.Period(f"{Y}-01", "M")) & (P.hold <= min(pd.Period(f"{Y}-12", "M"), ULTIMO)) & P.composite.notna()
        teL = (PL.hold >= pd.Period(f"{Y}-01", "M")) & (PL.hold <= min(pd.Period(f"{Y}-12", "M"), ULTIMO)) & PL.composite.notna()
        Tr = Pq[tr]
        for m in modelos:
            a = elige_alpha(Tr, y[tr], w[tr], quitar) if m == "M3" else None
            f, inf = ajusta(m, Tr, y[tr], w[tr], a)
            pred[m][te] = f(Pq[te])
            predL[m][teL] = f(PLq[teL])
            info[m][Y] = {k: v for k, v in inf.items() if k != "modelo"}
            if m == "M4":
                info[m][Y]["_modelo"] = inf["modelo"]
        print("  año", Y, "entrenamiento", int(tr.sum()), "filas", flush=True)
    return pred, predL, info


# ---------------------------------------------------------------- cartera
def cartera(Pfull, pred, estandariza=True):
    """Motor de p32 V0 por tramo con la predicción re-estandarizada por fecha (M0 se pasa tal cual: ya es el compuesto)."""
    out = []
    for nom, x, A, PX, sector, f in SEG_CACHE:
        D = Pfull[(Pfull.seg == nom) & pred.notna()]
        if D.empty:
            continue
        z = p32.estd(pred[D.index], D.date) if estandariza else pred[D.index]
        p = pd.DataFrame({"ticker": D.ticker, "date": D.date, "composite": z.values, "beta": D.beta})
        h = p33.simula(A, PX, sec_de(sector, A), p.dropna(subset=["composite"]))
        out.append(h)
    h = pd.concat(out).sort_index()
    return h[(h.index >= pd.Period(f"{PRIMER_ANIO}-01", "M")) & (h.index <= ULTIMO)]


def sec_de(sector, A):
    s = np.array([sector.get(t, "Other") for t in A.columns], dtype=object)
    return np.where(pd.isna(s), "Other", s).astype(str)


def deciles(D, pred, coste_pb=10):
    """Largo-corto por deciles a igual peso (descriptivo, como la guía 2.A): bruto y neto con ~10 pb por operación."""
    filas_, prev = {}, None
    for h, g in D.assign(p=pred).dropna(subset=["p"]).groupby("hold"):
        g = g[g.ret.notna()]
        q = pd.qcut(g.p.rank(method="first"), 10, labels=False)
        L, S = g.ticker[q == 9], g.ticker[q == 0]
        wt = pd.concat([pd.Series(1 / len(L), L.values), pd.Series(-1 / len(S), S.values)])
        bruto = g.ret[q == 9].mean() - g.ret[q == 0].mean()
        rot = (wt.sub(prev, fill_value=0).abs().sum() if prev is not None else wt.abs().sum())
        filas_[h] = (bruto, bruto - rot * coste_pb / 1e4, rot)
        prev = wt
    F = pd.DataFrame(filas_, index=["bruto", "neto", "rot"]).T
    return {"bruto": p28.met(F.bruto), "neto": p28.met(F.neto), "rotacion_media": float(F.rot.mean())}


def ff_mensual():
    FFD.mkdir(parents=True, exist_ok=True)
    base = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
    out = {}
    for nom, f in (("ff5", "F-F_Research_Data_5_Factors_2x3_CSV.zip"), ("umd", "F-F_Momentum_Factor_CSV.zip")):
        z = FFD / f
        if not z.exists():
            z.write_bytes(requests.get(base + f, timeout=120, headers={"User-Agent": "Mozilla/5.0 (research client)"}).content)
        txt = zipfile.ZipFile(z).read(zipfile.ZipFile(z).namelist()[0]).decode("latin-1").splitlines()
        rows = [l.split(",") for l in txt if l[:6].strip().isdigit() and len(l.split(",")[0].strip()) == 6]
        cols = [c.strip() for c in next(l for l in txt if l.startswith(",")).split(",")[1:]]
        d = pd.DataFrame([[float(v) for v in r[1:]] for r in rows], index=pd.PeriodIndex([r[0].strip() for r in rows], freq="M"), columns=cols)
        out[nom] = d[~d.index.duplicated()] / 100
    F = out["ff5"].join(out["umd"], how="inner")
    F.columns = [c.strip() for c in F.columns]
    return F


def spanning(s, F):
    import statsmodels.api as sm
    d = pd.concat([s.rename("y"), F], axis=1, join="inner").dropna()
    X = sm.add_constant(d[["Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom"]])
    m = sm.OLS(d.y, X).fit(cov_type="HAC", cov_kwds={"maxlags": 6})
    return {"alfa_anual": float(m.params["const"] * 12), "t_alfa": float(m.tvalues["const"]), "meses": len(d),
            "betas": {k: round(float(v), 3) for k, v in m.params.items() if k != "const"}}


# ---------------------------------------------------------------- backtest (solo tras "Lanzar p39")
SEG_CACHE = []


def backtest():
    global SEG_CACHE
    SEG_CACHE = list(segmentos())
    P, PL = cargar("P"), cargar("PL")
    R = {"preregistro": "results/p39_preregistro.json"}
    pred, predL, info = walk_forward(P, PL)
    pred["M0"], predL["M0"] = P.composite.where(pred["M1"].notna()), PL.composite.where(predL["M1"].notna())
    te = pred["M1"].notna()
    IC = pd.DataFrame({m: ic_por_fecha(P[te], pred[m][te]) for m in MODELOS})
    R["IC"] = {m: {"media": float(IC[m].mean()), "t_NW6": float(p28.nw_t(IC[m].values)), "meses": int(IC[m].notna().sum())} for m in MODELOS}
    pares = [("M1", "M0"), ("M2", "M1"), ("M3", "M2"), ("M4", "M3")] + [(m, "M0") for m in ("M2", "M3", "M4")]
    R["dIC"] = {f"{a}-{b}": {"media": float((IC[a] - IC[b]).mean()), "t_NW6": float(p28.nw_t((IC[a] - IC[b]).dropna().values))} for a, b in pares}
    R["M2_vs_M1_corr_predicciones"] = float(pd.concat([pred["M1"][te], pred["M2"][te]], axis=1).corr().iloc[0, 1])
    actual = "M0"
    for m in ("M1", "M2", "M3", "M4"):
        d = (IC[m] - IC[actual]).dropna()
        if p28.nw_t(d.values) >= 2:
            actual = m
    R["escalon_final"] = actual
    R["coeficientes_M1_M3_ultimo_anio"] = {m: dict(zip(TEMAS, info[m][ULTIMO.year]["coef"])) for m in ("M1", "M3")}
    R["alpha_ridge_por_anio"] = {Y: v["alpha"] for Y, v in info["M3"].items()}
    # cartera con el motor, dos brazos
    H, HL = {}, {}
    for m in MODELOS:
        H[m], HL[m] = cartera(P, pred[m], m != "M0"), cartera(PL, predL[m], m != "M0")
        print(m, "L3 neto TODOS", round(p28.met(H[m].neto)["sharpe"], 2), "LISTA", round(p28.met(HL[m].neto)["sharpe"], 2), flush=True)
    # comprobación: M0 debe reproducir p32 V0 (2017-2021) y p36 R0 (2022-2026)
    v0 = pd.read_csv(RES / "p34_series_netas.csv", index_col=0)
    v0.index = pd.PeriodIndex(v0.index, freq="M")
    r0 = pd.read_csv(RES / "p36_series_netas.csv", index_col=0)
    r0.index = pd.PeriodIndex(r0.index, freq="M")
    ref = pd.concat([v0["TODOS_V0"][(v0.index >= pd.Period("2017-01", "M")) & (v0.index <= pd.Period("2021-12", "M"))], r0["TODOS_R0"]])
    c0 = cartera(P, P.composite, False).neto
    R["M0_completo_reproduce_p33_V0_2017_2021_max_dif"] = float((c0 - ref)[c0.index <= pd.Period("2021-12", "M")].dropna().abs().max())
    R["M0_completo_vs_p36_R0_2022_2026"] = {"max_dif": float((c0 - ref)[c0.index >= pd.Period("2022-01", "M")].dropna().abs().max()),
                                            "corr": float(c0[c0.index >= pd.Period("2022-01", "M")].corr(ref))}
    # ruido numérico del motor: M0 con perturbaciones de 1e-12
    rng = np.random.default_rng(SEED)
    sr = [p28.met(cartera(P, P.composite.where(pred["M1"].notna()) + 1e-12 * rng.standard_normal(len(P)), False).neto)["sharpe"] for _ in range(5)]
    R["ruido_motor_M0_perturbado_1e-12"] = {"sharpe": sr, "rango": float(max(sr) - min(sr))}
    R["M0_oos_vs_p32_p36_corr"] = float(H["M0"].neto.corr(ref))   # M0 arranca de cero en 2017-01, como M1-M4
    R["L3"] = {}
    for brazo, HH in (("TODOS", H), ("LISTA_DARWINEX", HL)):
        for m in MODELOS:
            h = HH[m]
            e = {"neto": p28.met(h.neto), "bruto": p28.met(h.bruto), "rotacion": float(h.rotacion.mean()), "coste_anual": float(h.coste.mean() * 12),
                 "neto_2017_2021": p28.met(h.neto[h.index <= pd.Period("2021-12", "M")]), "neto_2022_2026": p28.met(h.neto[h.index >= pd.Period("2022-01", "M")])}
            if m != "M0":
                a, b = h.neto, HH["M0"].neto
                ae = a * (b.std() / a.std())
                e["dif_vs_M0"] = {"sharpe": e["neto"]["sharpe"] - p28.met(b)["sharpe"],
                                  "t_NW6_vol_igualada": float(p28.nw_t((ae - b).dropna().values)), "corr": float(a.corr(b))}
            R["L3"].setdefault(brazo, {})[m] = e
    R["deciles_TODOS"] = {m: deciles(P[te], pred[m][te]) for m in MODELOS}
    # diagnósticos
    y, w, ok = objetivo(P)
    bs = []
    for d_, g in P[ok].groupby("date"):
        bs.append(np.linalg.lstsq(X_lineal(g), y.loc[g.index].values, rcond=None)[0][1:])
    B = pd.DataFrame(bs, columns=TEMAS)
    R["FM_multivariante_2012_2026"] = {t: {"coef_medio": float(B[t].mean()), "t_NW6": float(p28.nw_t(B[t].values))} for t in TEMAS}
    R["valor_de_cada_compuesto_ridge"] = {}
    for t in TEMAS:
        pq, _, _ = walk_forward(P, PL, quitar=(t,), modelos=("M3",))
        d = (IC["M3"] - ic_por_fecha(P[te], pq["M3"][te])).dropna()
        R["valor_de_cada_compuesto_ridge"][t] = {"dIC_completo_menos_sin": float(d.mean()), "t_NW6": float(p28.nw_t(d.values))}
    if actual == "M4":
        sub = {"2017_2019": (2017, 2019), "2020_2022": (2020, 2022), "2023_2026": (2023, 2026)}
        shap = {}
        for k, (a, b) in sub.items():
            vals = []
            for Y in range(a, b + 1):
                g = info["M4"][Y]["_modelo"]
                D = P[te & (P.hold.dt.year == Y)]
                c = g.predict(D[TEMAS].values, pred_contrib=True)[:, :-1]
                vals.append(pd.DataFrame(c, columns=TEMAS).assign(**{f"x_{t}": D[t].values for t in TEMAS}))
            V = pd.concat(vals)
            shap[k] = {t: {"media_abs": float(V[t].abs().mean()), "corr_signo": float(V[t].corr(V[f"x_{t}"]))} for t in TEMAS}
        R["SHAP_M4"] = shap
    # ventana móvil de 10 años (sensibilidad; solo difiere de la creciente desde 2023)
    pv, _, _ = walk_forward(P, PL, ventana=120)
    tv = pv["M1"].notna() & (P.hold >= pd.Period("2023-01", "M"))
    R["sensibilidad_ventana_movil_10a_IC_2023_2026"] = {m: float(ic_por_fecha(P[tv], pv[m][tv]).mean()) for m in ("M1", "M2", "M3", "M4")}
    R["sensibilidad_ventana_creciente_IC_2023_2026"] = {m: float(IC[m][IC.index >= pd.Period("2023-01", "M")].mean()) for m in MODELOS}
    # spanning, PBO, DSR
    F = ff_mensual()
    R["spanning_L3_neto_TODOS"] = {m: spanning(H[m].neto, F) for m in ("M0", actual)}
    N = pd.DataFrame({m: H[m].neto for m in MODELOS}).dropna()
    R["PBO_L3_neto_TODOS_S10"] = pbo_cscv(N, S=10)
    mejor = max(MODELOS, key=lambda m: R["L3"]["TODOS"][m]["neto"]["sharpe"])
    R["DSR_mejor"] = {"modelo": mejor, "N": N_PRUEBAS_MUESTRA, "dsr": p28.dsr(H[mejor].neto.values, N_PRUEBAS_MUESTRA)}
    if actual == "M0":
        R["decision"] = "SE_MANTIENE_P32"
    else:
        e = R["L3"]["TODOS"][actual]
        R["decision"] = ("SUSTITUYE" if (e["dif_vs_M0"]["sharpe"] >= .10 and e["neto"]["sharpe"] >= .30 and e["dif_vs_M0"]["t_NW6_vol_igualada"] >= 2)
                         else "SE_MANTIENE_P32")
    IC.to_csv(RES / "p39_ic_mensual.csv")
    pd.DataFrame({**{f"TODOS_{m}": H[m].neto for m in MODELOS}, **{f"LISTA_{m}": HL[m].neto for m in MODELOS}}).to_csv(RES / "p39_series_netas.csv")
    (RES / "p39_resultado.json").write_text(json.dumps(R, indent=1, ensure_ascii=False, default=str))
    print("ESCALON", actual, "| DECISION", R["decision"], "| IC", {m: round(R["IC"][m]["media"], 4) for m in MODELOS})


if __name__ == "__main__":
    {"construir": construir, "backtest": backtest}[sys.argv[1]]()
