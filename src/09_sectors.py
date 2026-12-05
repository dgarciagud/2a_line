"""Fase 9 (ampliación): sectores inferidos y consideraciones sectoriales.

El panel CPZ no trae código SIC ni PERMNO, así que el sector de cada acción se
INFIERE, sin look-ahead:

A. Reenlace de identificadores. El id anónimo cambia de espacio en los cortes de
   tensor (1986-12 -> 1987-01 y 1991-12 -> 1992-01). Se reenlaza con asignación
   óptima (húngaro) sobre las características contables, que cambian despacio, y
   el retorno de diciembre (que reaparece en enero como ST_REV). Validado en
   cambios de diciembre a enero dentro de un tensor (precisión ~99,9 %).
B. Sector por comovimiento (método principal). Cada mes t, con los retornos de
   t-60..t-1 (mín. 24 meses), se correlaciona el retorno en exceso del mercado de
   cada acción con el de las 49 industrias de French; se asigna la industria de
   mayor correlación y su sector amplio (12 sectores al estilo FF12).
C. Comprobación cruzada: k-means mensual (k=12) sobre los rangos de
   características que delatan el sector (márgenes, rotación, dividendos,
   apalancamiento, beta...). Se compara con B mediante ARI/NMI.
D. Validación de B: estabilidad, R^2 fuera de muestra de los dummies de sector
   frente a placebos, y correlación de los sectores inferidos con los de French.
E. Aplicaciones (según UNIVERSE): exposición sectorial de las carteras de los
   modelos (asignación sectorial vs selección), carteras neutrales por sector,
   factor de momentum industrial (Moskowitz y Grinblatt, 1999) en el spanning,
   momentum de empresa vs de industria y características relativas a la
   industria (Asness, Porter y Stevens, 2000).

La inferencia (A-D) es común a todos los universos y se guarda en
data/processed/sectors.parquet. Las aplicaciones (E) se ejecutan para el
universo de la variable UNIVERSE.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from common import (BASE_PROC, CHARS, FIG, PROC, SEED, TAB, UNIVERSE, load_factors, load_panel, log_trial,
                    nw_ols, nw_tstat, sharpe)
from wf import decile_ls, ic_series, spanning

WIN, MIN_OBS = 60, 24
SLOW = [c for c in CHARS if c not in ("ST_REV", "r2_1", "r12_2", "r12_7", "r36_13", "Rel2High", "SUV",
                                      "Spread", "LT_Rev", "Variance", "IdioVol", "Resid_Var", "Beta",
                                      "MktBeta", "LTurnover")]
LINK_MAX_COST = 0.25
SIGNATURE = ["ATO", "PCM", "PM", "SGA2S", "OL", "Lev", "D2P", "Beta", "MktBeta", "IdioVol", "AT", "C",
             "NOA", "CTO", "PROF", "A2ME", "D2A", "Investment", "BEME", "OA"]
# 49 industrias de French -> 12 sectores amplios (aproximación a FF12 por la descripción SIC)
FF12 = {
    "NoDur": ["Agric", "Food", "Soda", "Beer", "Smoke", "Toys", "Hshld", "Clths", "Txtls"],
    "Durbl": ["Autos"],
    "Manuf": ["Rubbr", "BldMt", "Steel", "FabPr", "Mach", "ElcEq", "Aero", "Ships", "Guns", "Paper", "Boxes"],
    "Enrgy": ["Coal", "Oil"],
    "Chems": ["Chems"],
    "BusEq": ["Hardw", "Softw", "Chips", "LabEq"],
    "Telcm": ["Telcm"],
    "Utils": ["Util"],
    "Shops": ["Whlsl", "Rtail", "Meals"],
    "Hlth": ["Hlth", "MedEq", "Drugs"],
    "Money": ["Banks", "Insur", "RlEst", "Fin"],
    "Other": ["Fun", "Books", "Cnstr", "Gold", "Mines", "PerSv", "BusSv", "Trans", "Other"],
}
IND2SEC = {i: s for s, inds in FF12.items() for i in inds}
SECTORS = list(FF12)


# --------------------------------------------------------------------------
# A. Reenlace de identificadores entre tensores
# --------------------------------------------------------------------------
def link_boundary(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    XA = np.c_[(a.ret.rank(pct=True).values - 0.5) * 3, a[SLOW].values]
    XB = np.c_[b.ST_REV.values * 3, b[SLOW].values]
    C = ((XA[:, None, :] - XB[None, :, :]) ** 2).sum(-1) / len(SLOW) * 16
    i, j = linear_sum_assignment(C)
    m = pd.DataFrame({"pa": a.permno.values[i], "pb": b.permno.values[j], "cost": C[i, j]})
    return m[m.cost < LINK_MAX_COST]


def build_links(p: pd.DataFrame) -> pd.DataFrame:
    """Devuelve permno -> fid (identificador de empresa unificado entre tensores)."""
    fid = {int(x): int(x) for x in p.permno.unique()}
    rows = []
    for T in ["1986-12-31", "1991-12-31"]:
        T = pd.Timestamp(T)
        a, b = p[p.date == T], p[p.date == T + pd.offsets.MonthEnd(1)]
        m = link_boundary(a, b)
        for pa, pb in zip(m.pa, m.pb):
            fid[int(pb)] = fid[int(pa)]
        rows.append({"corte": f"{T.date()} -> {(T + pd.offsets.MonthEnd(1)).date()}",
                     "acciones_antes": len(a), "acciones_despues": len(b), "enlazadas": len(m),
                     "pct_enlazadas_de_despues": len(m) / len(b)})
    # fid de los ids enlazados en el 2.º corte que venían del 1.º
    for k in list(fid):
        while fid[k] != k and fid[fid[k]] != fid[k]:
            fid[k] = fid[fid[k]]
    pd.DataFrame(rows).to_csv(TAB / "f9_reenlace_ids.csv", index=False, float_format="%.4f")
    return pd.Series(fid, name="fid").rename_axis("permno").reset_index()


# --------------------------------------------------------------------------
# B. Sector por comovimiento con las 49 industrias
# --------------------------------------------------------------------------
def masked_corr(X: np.ndarray, M: np.ndarray, Y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Correlación de cada columna de X (con máscara M) con cada columna de Y."""
    Xm = np.where(M, X, 0.0)
    Mf = M.astype(float)
    n = Mf.sum(0)
    Sx, Sxx = Xm.sum(0), (Xm ** 2).sum(0)
    Sy, Syy = Mf.T @ Y, Mf.T @ (Y ** 2)
    Sxy = Xm.T @ Y
    cov = Sxy - Sx[:, None] * Sy / n[:, None]
    vx = Sxx - Sx ** 2 / n
    vy = Syy - Sy ** 2 / n[:, None]
    with np.errstate(invalid="ignore", divide="ignore"):
        return cov / np.sqrt(vx[:, None] * vy), n


def infer_sectors(p: pd.DataFrame) -> pd.DataFrame:
    F = load_factors()
    mkt = F["Mkt-RF"] + F["RF"]
    I = pd.read_parquet(BASE_PROC / "ff49_vw.parquet")
    I = I.where(I > -0.99)  # -99.99 = sin dato
    inds = list(I.columns)
    R = p.pivot_table(index="date", columns="fid", values="ret")
    R = R.reindex(pd.date_range(R.index.min(), R.index.max(), freq="ME"))
    Xadj = R.sub(mkt.reindex(R.index), axis=0)
    Yadj = I.reindex(R.index).sub(mkt.reindex(R.index), axis=0)
    present = p.groupby("date").fid.apply(lambda s: s.values)
    out = []
    for k, t in enumerate(R.index):
        if k < MIN_OBS or t not in present.index:
            continue
        lo = max(0, k - WIN)
        W, Y = Xadj.iloc[lo:k], Yadj.iloc[lo:k]
        okY = Y.notna().all(1).values
        cols = present[t]
        Wv = W[cols].values[okY]
        M = ~np.isnan(Wv)
        C, n = masked_corr(np.nan_to_num(Wv), M, Y.values[okY])
        good = n >= MIN_OBS
        C = C[good]
        j = np.nanargmax(np.where(np.isnan(C), -9, C), axis=1)
        srt = np.sort(np.nan_to_num(C, nan=-9), axis=1)
        out.append(pd.DataFrame({"date": t, "fid": cols[good], "ind49": np.array(inds)[j],
                                 "corr": C[np.arange(len(j)), j], "margen": srt[:, -1] - srt[:, -2],
                                 "n_obs": n[good].astype(int)}))
    S = pd.concat(out, ignore_index=True)
    S["sector12"] = S.ind49.map(IND2SEC)
    return S


# --------------------------------------------------------------------------
# C. Comprobación cruzada con k-means sobre rangos de características
# --------------------------------------------------------------------------
def kmeans_check(p: pd.DataFrame, S: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    d = p[["date", "permno", "fid"] + SIGNATURE].merge(S[["date", "fid", "sector12", "ind49"]], on=["date", "fid"])
    rows = []
    for t, g in d.groupby("date"):
        if t.month != 12:  # un corte al año basta para la comprobación
            continue
        km = KMeans(12, n_init=4, random_state=SEED).fit_predict(g[SIGNATURE].values)
        lab = g.sector12.values
        rows.append({"date": t, "n": len(g), "ARI": adjusted_rand_score(lab, km), "NMI": normalized_mutual_info_score(lab, km),
                     "NMI_placebo": normalized_mutual_info_score(rng.permutation(lab), km),
                     "pureza": pd.crosstab(km, lab).max(1).sum() / len(g)})
    return pd.DataFrame(rows).set_index("date")


# --------------------------------------------------------------------------
# D. Validación del método principal
# --------------------------------------------------------------------------
def validate(p: pd.DataFrame, S: pd.DataFrame) -> dict:
    rng = np.random.default_rng(SEED)
    d = p[["date", "fid", "ret"]].merge(S[["date", "fid", "sector12", "ind49", "corr"]], on=["date", "fid"])
    cov = d.groupby("date").size() / p.groupby("date").size().reindex(d.date.unique())
    # estabilidad mes a mes
    S2 = S.sort_values(["fid", "date"])
    prev = S2.groupby("fid")[["ind49", "sector12", "date"]].shift(1)
    cont = (S2.date - prev.date).dt.days.between(27, 32)
    stab49 = (S2.ind49 == prev.ind49)[cont].mean()
    stab12 = (S2.sector12 == prev.sector12)[cont].mean()

    # R^2 fuera de muestra: sector asignado con datos hasta t-1, retorno de t
    def r2(g, lab):
        m = g.groupby(lab).ret.transform("mean")
        return 1 - ((g.ret - m) ** 2).sum() / ((g.ret - g.ret.mean()) ** 2).sum()
    rows = []
    for t, g in d.groupby("date"):
        g = g.copy()
        g["pl12"] = rng.permutation(g.sector12.values)
        g["pl49"] = rng.permutation(g.ind49.values)
        rows.append({"date": t, "R2_sector12": r2(g, "sector12"), "R2_placebo12": r2(g, "pl12"),
                     "R2_ind49": r2(g, "ind49"), "R2_placebo49": r2(g, "pl49")})
    Rq = pd.DataFrame(rows).set_index("date")
    # sectores inferidos (EW) frente a las industrias de French del mismo mes
    I = pd.read_parquet(BASE_PROC / "ff49_vw.parquet")
    I = I.where(I > -0.99)
    E = d.groupby(["date", "ind49"]).ret.mean().unstack()
    cnt = d.groupby(["date", "ind49"]).size().unstack()
    cors = {}
    for k in E.columns:
        ok = cnt[k] >= 5
        if ok.sum() >= 60:
            cors[k] = E.loc[ok, k].corr(I[k].reindex(E.index[ok]))
    Isec = pd.DataFrame({s: I[inds].mean(1) for s, inds in FF12.items()})
    Esec = d.groupby(["date", "sector12"]).ret.mean().unstack()
    cs = {s: Esec[s].corr(Isec[s].reindex(Esec.index)) for s in SECTORS if s in Esec}
    res = {"cobertura_media": float(cov.mean()), "estabilidad_mensual_ind49": float(stab49),
           "estabilidad_mensual_sector12": float(stab12),
           **{k: float(v) for k, v in Rq.mean().items()},
           "corr_mediana_ind49_vs_French": float(np.median(list(cors.values()))),
           "corr_sector12_vs_French": {k: float(v) for k, v in cs.items()},
           "corr_media_maxima_asignacion": float(d["corr"].mean())}
    Rq.to_csv(TAB / "f9_r2_sectores_por_mes.csv", float_format="%.5f")
    pd.Series(cors).sort_values().to_csv(TAB / "f9_corr_ind49_vs_French.csv", float_format="%.4f")
    return res


# --------------------------------------------------------------------------
# E. Aplicaciones
# --------------------------------------------------------------------------
def industry_momentum() -> pd.Series:
    """Momentum industrial (Moskowitz y Grinblatt, 1999): 49 industrias, formación
    t-6..t-1, compra el 30 % de mejor retorno y vende el 30 % peor, equiponderado."""
    I = pd.read_parquet(BASE_PROC / "ff49_vw.parquet")
    I = I.where(I > -0.99)
    past = np.exp(np.log1p(I).rolling(6).sum()) - 1
    past = past.shift(1)
    rk = past.rank(axis=1, pct=True)
    w = (rk > 0.7).astype(float).div((rk > 0.7).sum(1), axis=0) - \
        (rk <= 0.3).astype(float).div((rk <= 0.3).sum(1), axis=0)
    return (w * I).sum(1, min_count=1).where(past.notna().sum(1) > 30).rename("INDMOM")


def frames_with_preds():
    """Paneles de descubrimiento y holdout alineados con las predicciones guardadas."""
    comp = pd.read_parquet(PROC / "composites.parquet").sort_values(["rdate", "permno"]).reset_index(drop=True)
    out = {}
    for per, (a, b, f) in {"desc": ("1967-01-01", "2003-12-31", "preds_disc.parquet"),
                           "hold": ("2004-01-01", "2016-12-31", "preds_hold.parquet")}.items():
        d = comp[(comp.rdate >= a) & (comp.rdate <= b)].reset_index(drop=True)
        P = pd.read_parquet(PROC / f)
        assert len(P) == len(d), (per, len(P), len(d))
        out[per] = (d, P)
    return out


def sector_decomposition(d: pd.DataFrame, pred: pd.Series, sec: pd.Series) -> pd.DataFrame:
    """LS decil 10-1 = asignación sectorial + selección dentro del sector.

    Asignación(t) = sum_s (w_largo_s - w_corto_s) * r_medio_s(t), con r_medio_s el
    retorno equiponderado del sector s en el universo. Selección = LS - asignación.
    """
    m = pred.notna() & sec.notna()
    x = pd.DataFrame({"rdate": d.rdate[m], "p": pred[m], "ret": d.ret[m], "s": sec[m]})
    x["q"] = x.groupby("rdate").p.transform(lambda s: np.ceil(s.rank(method="first") / len(s) * 10))
    rs = x.groupby(["rdate", "s"]).ret.mean()
    L = x[x.q == 10].groupby(["rdate", "s"]).size().div(x[x.q == 10].groupby("rdate").size(), level=0)
    Sh = x[x.q == 1].groupby(["rdate", "s"]).size().div(x[x.q == 1].groupby("rdate").size(), level=0)
    dw = L.sub(Sh, fill_value=0)
    alloc = (dw * rs.reindex(dw.index)).groupby(level=0).sum()
    ls = x[x.q == 10].groupby("rdate").ret.mean() - x[x.q == 1].groupby("rdate").ret.mean()
    tilt = 0.5 * dw.abs().groupby(level=0).sum()
    return pd.DataFrame({"LS": ls, "asignacion": alloc, "seleccion": ls - alloc, "inclinacion": tilt})


def neutral_pred(d: pd.DataFrame, pred: pd.Series, sec: pd.Series) -> pd.Series:
    """Percentil de la predicción dentro de (mes, sector): deciles neutrales por sector."""
    m = pred.notna() & sec.notna()
    x = pd.DataFrame({"rdate": d.rdate[m], "p": pred[m], "s": sec[m]})
    return x.groupby(["rdate", "s"]).p.rank(pct=True).reindex(d.index)


def ic_fast(dates, x, y) -> pd.Series:
    d = pd.DataFrame({"t": dates, "x": x, "y": y}).dropna()
    d["x"] = d.groupby("t").x.rank()
    d["y"] = d.groupby("t").y.rank()
    return d.groupby("t")[["x", "y"]].apply(lambda g: np.corrcoef(g.x, g.y)[0, 1])


def main():
    sec_file = BASE_PROC / "sectors.parquet"
    if not sec_file.exists():
        p = pd.read_parquet(BASE_PROC / "panel.parquet", columns=["date", "permno", "ret"] + CHARS)
        links = build_links(p)
        p = p.merge(links, on="permno")
        S = infer_sectors(p)
        S = S.merge(p[["date", "fid", "permno"]], on=["date", "fid"])
        S.to_parquet(sec_file, index=False)
        links.to_parquet(BASE_PROC / "firm_links.parquet", index=False)
        K = kmeans_check(p, S)
        K.to_csv(TAB / "f9_kmeans_vs_retornos.csv", float_format="%.4f")
        V = validate(p, S)
        V["kmeans_ARI_medio"] = float(K.ARI.mean())
        V["kmeans_NMI_medio"] = float(K.NMI.mean())
        V["kmeans_NMI_placebo"] = float(K.NMI_placebo.mean())
        V["kmeans_pureza_media"] = float(K.pureza.mean())
        json.dump(V, open(TAB / "f9_validacion_sectores.json", "w"), indent=1)
        print(json.dumps(V, indent=1))
        # composición sectorial inferida por década
        comp = S.groupby([S.date.dt.year // 10 * 10, "sector12"]).size().unstack().apply(lambda r: r / r.sum(), axis=1)
        comp.to_csv(TAB / "f9_composicion_sectorial.csv", float_format="%.4f")
    S = pd.read_parquet(sec_file)

    # ---------------- Aplicaciones para el universo actual ----------------
    print("Universo:", UNIVERSE)
    F = load_factors()
    IM = industry_momentum()
    F7 = F.join(IM)
    fr = frames_with_preds()
    models = {"comp_wols": "OLS agrupada (compuestos), PRINCIPAL", "comp_lgbm": "LightGBM (compuestos)",
              "char46_lgbm": "LightGBM (46)", "char46_ebm": "EBM (46)", "char46_ridge": "Ridge (46)"}
    rows_dec, rows_neu, rows_sp = [], [], []
    for per, (d, P) in fr.items():
        sm = d[["rdate", "permno"]].merge(S[["date", "permno", "sector12"]].rename(columns={"date": "rdate"}),
                                          on=["rdate", "permno"], how="left")
        sec = pd.Series(sm.sector12.values, index=d.index)
        cover = sec.notna().groupby(d.rdate).mean().mean()
        for key, lab in models.items():
            if key not in P:
                continue
            pred = P[key]
            # 1) descomposición sectorial
            D = sector_decomposition(d, pred, sec).dropna()
            rows_dec.append({"universo": UNIVERSE, "periodo": per, "modelo": lab, "cobertura_sector": cover,
                             "LS_bruto_%mes": 100 * D.LS.mean(), "asignacion_%mes": 100 * D.asignacion.mean(),
                             "t_asignacion": nw_tstat(D.asignacion)[1], "seleccion_%mes": 100 * D.seleccion.mean(),
                             "t_seleccion": nw_tstat(D.seleccion)[1],
                             "pct_varianza_LS_por_asignacion": D.asignacion.var() / D.LS.var(),
                             "inclinacion_sectorial_media": D.inclinacion.mean(),
                             "Sharpe_asignacion": sharpe(D.asignacion), "Sharpe_seleccion": sharpe(D.seleccion)})
            # 2) neutral por sector vs mismo subconjunto sin neutralizar
            pm = pred.where(sec.notna())
            pn = neutral_pred(d, pred, sec)
            for tag, pp in [("sin neutralizar (mismo subconjunto)", pm), ("neutral por sector", pn)]:
                ic = ic_series(d, pp)
                ls = decile_ls(d, pp)
                sp = spanning(ls.net)
                rows_neu.append({"universo": UNIVERSE, "periodo": per, "modelo": lab, "version": tag,
                                 "IC": ic.mean(), "t_IC": nw_tstat(ic)[1], "Sharpe_neto": sharpe(ls.net),
                                 "LS_neto_%mes": 100 * ls.net.mean(), "turnover": ls.turnover.mean(),
                                 "alfa_FF5UMD_%mes": sp["alpha_%mes"], "t_alfa": sp["t_alpha"]})
                if tag == "neutral por sector" and per == "desc":
                    log_trial(f"F9_neutral_sector_{key}", "F9_sectores", ls.net, {"modelo": lab})
            # 3) spanning con momentum industrial
            ls = decile_ls(d, pm)
            for fs, nm in [(("Mkt-RF", "SMB", "HML", "RMW", "CMA", "UMD"), "FF5+UMD"),
                           (("Mkt-RF", "SMB", "HML", "RMW", "CMA", "UMD", "INDMOM"), "FF5+UMD+INDMOM")]:
                y = pd.concat([ls.net.rename("y"), F7[list(fs)]], axis=1, join="inner").dropna()
                r = nw_ols(y.y, y[list(fs)])
                rows_sp.append({"universo": UNIVERSE, "periodo": per, "serie": lab, "factores": nm,
                                "alfa_%mes": 100 * r.params["const"], "t_alfa": r.tvalues["const"],
                                "b_INDMOM": r.params.get("INDMOM", np.nan), "t_INDMOM": r.tvalues.get("INDMOM", np.nan),
                                "R2": r.rsquared})
        # clusters supervivientes en el spanning con INDMOM
        cl = json.load(open(PROC / "clusters.json"))
        for k in cl["survivors"]:
            ls = decile_ls(d, d[k].astype(float))
            for fs, nm in [(("Mkt-RF", "SMB", "HML", "RMW", "CMA", "UMD"), "FF5+UMD"),
                           (("Mkt-RF", "SMB", "HML", "RMW", "CMA", "UMD", "INDMOM"), "FF5+UMD+INDMOM")]:
                y = pd.concat([ls.net.rename("y"), F7[list(fs)]], axis=1, join="inner").dropna()
                r = nw_ols(y.y, y[list(fs)])
                rows_sp.append({"universo": UNIVERSE, "periodo": per, "serie": f"cluster {k}", "factores": nm,
                                "alfa_%mes": 100 * r.params["const"], "t_alfa": r.tvalues["const"],
                                "b_INDMOM": r.params.get("INDMOM", np.nan), "t_INDMOM": r.tvalues.get("INDMOM", np.nan),
                                "R2": r.rsquared})
    DEC = pd.DataFrame(rows_dec); NEU = pd.DataFrame(rows_neu); SP = pd.DataFrame(rows_sp)
    DEC.to_csv(TAB / "f9_descomposicion_sectorial.csv", index=False, float_format="%.4f")
    NEU.to_csv(TAB / "f9_carteras_neutrales_sector.csv", index=False, float_format="%.4f")
    SP.to_csv(TAB / "f9_spanning_momentum_industrial.csv", index=False, float_format="%.4f")
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(DEC.round(3).to_string()); print(NEU.round(3).to_string()); print(SP.round(3).to_string())

    # 4) momentum de empresa vs de industria y 5) características relativas a la industria
    pan = load_panel(None, cols=CHARS + ["permno", "ret", "y_rank"])
    pan = pan.merge(S[["date", "permno", "sector12", "ind49"]], on=["date", "permno"], how="left")
    pan = pan[pan.sector12.notna()].reset_index(drop=True)
    I = pd.read_parquet(BASE_PROC / "ff49_vw.parquet")
    I = I.where(I > -0.99)
    ind_mom = (np.exp(np.log1p(I).rolling(11).sum()) - 1).shift(2)  # 12-2 de la industria, conocido en t-1
    im = ind_mom.stack().rename("ind_r12_2").reset_index()
    im.columns = ["date", "ind49", "ind_r12_2"]
    pan = pan.merge(im, on=["date", "ind49"], how="left")
    pan["r12_2_rel"] = pan.r12_2 - pan.groupby(["date", "sector12"]).r12_2.transform("mean")
    per_mask = {"desc": (pan.date >= "1967-01-01") & (pan.date <= "2003-12-31"),
                "hold": (pan.date >= "2004-01-01") & (pan.date <= "2016-12-31")}
    rows_m = []
    for per, msk in per_mask.items():
        q = pan[msk]
        for nm, col in [("momentum de la acción (r12_2)", "r12_2"),
                        ("momentum de su industria inferida (FF49, 12-2)", "ind_r12_2"),
                        ("momentum relativo a su sector (r12_2 - media del sector)", "r12_2_rel")]:
            ic = ic_fast(q.date.values, q[col].values, q.y_rank.values)
            rows_m.append({"universo": UNIVERSE, "periodo": per, "señal": nm, "IC": ic.mean(), "t_IC": nw_tstat(ic)[1]})
    M = pd.DataFrame(rows_m)
    M.to_csv(TAB / "f9_momentum_empresa_vs_industria.csv", index=False, float_format="%.4f")
    print(M.round(4).to_string())

    rows_c = []
    g = pan.groupby(["date", "sector12"])
    for c in CHARS:
        rel = g[c].rank(pct=True)
        for per, msk in per_mask.items():
            q = pan[msk]
            ic_raw = ic_fast(q.date.values, q[c].values, q.y_rank.values)
            ic_rel = ic_fast(q.date.values, rel[msk].values, q.y_rank.values)
            dif = (ic_rel - ic_raw).dropna()
            rows_c.append({"universo": UNIVERSE, "periodo": per, "char": c, "IC_bruta": ic_raw.mean(),
                           "t_bruta": nw_tstat(ic_raw)[1], "IC_relativa_sector": ic_rel.mean(),
                           "t_relativa": nw_tstat(ic_rel)[1],
                           "mejora_|IC|": np.sign(ic_raw.mean()) * dif.mean(),
                           "t_mejora": np.sign(ic_raw.mean()) * nw_tstat(dif)[1]})
    CR = pd.DataFrame(rows_c)
    CR.to_csv(TAB / "f9_caracteristicas_relativas_sector.csv", index=False, float_format="%.4f")
    with pd.option_context("display.width", 250, "display.max_rows", 120):
        print(CR[CR.periodo == "desc"].sort_values("t_mejora").round(4).to_string())

    # figura: descomposición sectorial del modelo principal
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, per in zip(axes, ["desc", "hold"]):
        d, P = fr[per]
        sm = d[["rdate", "permno"]].merge(S[["date", "permno", "sector12"]].rename(columns={"date": "rdate"}),
                                          on=["rdate", "permno"], how="left")
        D = sector_decomposition(d, P["comp_wols"], pd.Series(sm.sector12.values, index=d.index)).dropna()
        ax.plot(D.index, D.LS.cumsum(), label="LS total", lw=1.2)
        ax.plot(D.index, D.asignacion.cumsum(), label="asignación sectorial", lw=1)
        ax.plot(D.index, D.seleccion.cumsum(), label="selección dentro del sector", lw=1)
        ax.axhline(0, color="k", lw=.5); ax.set_title(f"Modelo principal · {per} · {UNIVERSE}", fontsize=9)
        ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(FIG / "f9_descomposicion_sectorial.png", dpi=120)


if __name__ == "__main__":
    main()
