"""p22 — Plan integrado: universo operable en Darwinex, señales limpias de factores
conocidos, pesos bayesianos por familia y cartera neutral a beta y sector.

Pasos (todo en tiempo real: cada decisión del mes t solo usa información hasta t-1;
el prior viene de CPZ 1967-2016, antes del periodo S&P 2017-2026):
 0. Universo B por reglas (miembros S&P 500 en t-1; liquidez mediana 3m >= 50 M$
    deflactada; precio >= 10 $; sin REIT SIC 6798; sin sociedades extranjeras) y
    universo A (S&P 500 ∩ lista Darwinex de hoy, con sesgo de supervivencia).
 1. Descomposición en FF5 + UMD + BAB (results/p22_descomposicion.csv).
 2. Familias de la literatura; puntuación de familia limpia de beta, tamaño,
    industria, volatilidad y (salvo valor/momentum) de valor y momentum.
 3. Prior = IC medio CPZ top-500 1967-2016 x 0,5; actualización EWMA (vida media 36 m)
    con contracción k = tau²/(tau²+SE²); w ∝ Σ⁻¹μ (Ledoit-Wolf), μ neto de coste,
    límites 0-35 %; revisión trimestral; escalado por volatilidad (6 m).
 4. Cartera: puntuación compuesta proyectada fuera de sector y beta (Vasicek),
    bruto 2, máx. 2 % por acción, banda de no negociación 0,25 pp; costes Darwinex.
 5. Preregistro (results/p22_preregistro.json) escrito antes de calcular resultados.
"""
import importlib
import json
import sys
from pathlib import Path

sys.path.insert(0, "/home/user/tfm_2a/src")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm, skew, kurtosis
from sklearn.covariance import LedoitWolf
import statsmodels.api as sm

from hypotheses import HYP

m18 = importlib.import_module("p18_oos_2022_2026")
p8 = importlib.import_module("p8_sectors")

ROOT = Path(__file__).resolve().parents[1]
EXT = ROOT / "data" / "processed" / "ext2026"
RES = ROOT / "results"
FIG = RES / "figures"
OUT = EXT / "integrado"
OUT.mkdir(exist_ok=True)
BASE = Path("/home/user/tfm_2a/data/processed")
SUB = ROOT / "data" / "raw" / "edgar" / "submissions"

FAM = {
    "valor": ["BEME", "A2ME", "CF2P", "D2P", "E2P", "S2P", "Q"],
    "rentabilidad": ["PROF", "OP", "ROA", "ROE", "RNA", "PM", "PCM", "ATO"],
    "inversion": ["Investment", "NOA", "DPI2A", "AC", "OA"],
    "momentum": ["r12_2", "r12_7", "Rel2High"],
    "reversion": ["ST_REV"],
    "riesgo_bajo": ["Variance", "IdioVol", "Resid_Var"],
    "liquidez": ["LTurnover", "Spread"],
}
FAMS = list(FAM)
P = dict(adv_min=50e6, precio_min=10.0, haircut=0.5, hl=36, cap_fam=0.35, cap_acc=0.02,
         banda=0.0025, vol_ventana=6, vol_lt=36, vol_mult=(0.5, 1.5), bruto=2.0,
         comision=0.02, hs_suelo=1e-4, hs_principal=0.0003, swap_largo=-0.0002, swap_corto=0.0001,
         valor_timing=0.25, sigma_ventana=60, sigma_min=36)
OOS0, OOS1 = "2022-01", "2026-11"
US = set("AL AK AZ AR CA CO CT DE FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM "
         "NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY DC PR".split())


def preregister():
    f = RES / "p22_preregistro.json"
    if f.exists():
        return
    f.write_text(json.dumps({
        "fecha": "2026-12-14",
        "aviso": "2022-2026 ya se había visto en p18-p20: es prueba de cordura, no evidencia limpia de alfa. "
                 "La prueba limpia es la cartera simulada desde enero de 2027.",
        "familias": FAM,
        "sin_familia": "AT, C, CF, CTO, D2A, FC2Y, Lev, OL, SGA2S, NI, SUV, LME, LT_Rev, r36_13, r2_1 (tamaño o sin teoría clara)",
        "parametros": P,
        "variantes": {"principal": "universo B, sin timing de valor",
                      "A_lista_hoy": "universo S&P ∩ lista Darwinex 2026-12-14",
                      "VT": "universo B + timing de valor ±25 % por diferencial de valoración"},
        "sensibilidad": "half-spread 0/5/10 pb; swaps tabla Darwinex (-0,02 %/día largos, +0,01 %/día cortos)",
        "exito": "principal: Sharpe neto 2022-01..2026-11 > 0 con t > 2 y alfa FF5+UMD+BAB con t > 2",
    }, indent=1, ensure_ascii=False))


# ---------------------------------------------------------------- utilidades
def crank(x):
    """Rango transversal en [-0.5, 0.5]."""
    return x.rank(pct=True) - 0.5 - 0.5 / x.notna().sum()


def zs(x):
    s = x.std()
    return ((x - x.mean()) / s).clip(-3, 3) if s > 0 else x * 0


def family_scores(g):
    out = {}
    for f, cs in FAM.items():
        cols = [c for c in cs if c in g]
        R = pd.concat([crank(g[c]) * (HYP.loc[c, "signo_esperado"] or 1) for c in cols], axis=1)
        out[f] = R.mean(axis=1)
    F = pd.DataFrame(out, index=g.index)
    return F.apply(lambda s: zs(s.fillna(s.mean())))


def residualize(F, ctrl, ind):
    """Limpia cada familia de los controles (FWL: industria por desmedia)."""
    out = {}
    for f in FAMS:
        X = ctrl.copy()
        if f == "riesgo_bajo":
            X = X.drop(columns=["vol"])
        if f not in ("valor", "momentum"):
            X = X.assign(val=F["valor"], mom=F["momentum"])
        if f == "liquidez":
            X = X.drop(columns=["size"])   # la rotación es su propia señal; el tamaño se queda en LTurnover
        y = F[f]
        Z = pd.concat([y, X], axis=1)
        Z = Z - Z.groupby(ind.values).transform("mean").values
        b, *_ = np.linalg.lstsq(Z.iloc[:, 1:].values, Z.iloc[:, 0].values, rcond=None)
        out[f] = zs(pd.Series(Z.iloc[:, 0].values - Z.iloc[:, 1:].values @ b, index=F.index))
    return pd.DataFrame(out)


def fam_stats(g, S):
    """IC de rango, retorno del factor de bruto unitario y pesos para rotación."""
    r = g["ret"]
    ic = S.corrwith(r.rank(), method="spearman")
    W = S.div(S.abs().sum())
    return ic, (W.mul(r, axis=0)).sum(), W


# ---------------------------------------------------------------- prior CPZ
def prior_cpz():
    f = OUT / "cpz_familias.parquet"
    if f.exists():
        return pd.read_parquet(f)
    cols = sorted({c for cs in FAM.values() for c in cs} | {"Beta", "LME"})
    D = pd.read_parquet(BASE / "panel.parquet", columns=["date", "permno", "ret"] + cols)
    S = pd.read_parquet(BASE / "sectors.parquet", columns=["date", "permno", "ind49"])
    D = D.merge(S, on=["date", "permno"], how="left")
    rows, prev = [], None
    for dt, g in D.groupby("date"):
        g = g[g.LME >= g.LME.nlargest(500).min()].dropna(subset=["ret"]).set_index("permno")
        F = family_scores(g)
        ctrl = pd.DataFrame({"beta": crank(g.Beta).fillna(0), "size": crank(g.LME).fillna(0),
                             "vol": crank(g.Variance).fillna(0)})
        Sx = residualize(F, ctrl, g.ind49.fillna("Other"))
        ic, fr, W = fam_stats(g, Sx)
        to = W.sub(prev, fill_value=0).abs().sum() if prev is not None else W.abs().sum() * np.nan
        prev = W
        for fa in FAMS:
            rows.append((dt, fa, ic[fa], fr[fa], to[fa], g.ret.std()))
    R = pd.DataFrame(rows, columns=["date", "fam", "ic", "fr", "to", "sd_ret"])
    R.to_parquet(f)
    return R


# ---------------------------------------------------------------- panel S&P
def sic_inc(ciks):
    out = {}
    for c in pd.Series(ciks).dropna().unique():
        fj = SUB / f"CIK{int(c):010d}.json"
        if fj.exists():
            j = json.load(open(fj))
            s = j.get("sic")
            out[c] = (float(s) if s not in (None, "") else np.nan, j.get("stateOfIncorporation") or "")
    return out


def darwinex_tk():
    s = pd.DataFrame(json.load(open(ROOT / "data" / "raw" / "darwinex" / "spreads_2026-12-14.json"))["stocks"])
    s["tk"] = s.asset.map(lambda a: {"BRKb": "BRK-B"}.get(a, a.replace(".", "-")))
    return s


def build_panel():
    f = OUT / "panel.parquet"
    if f.exists():
        return pd.read_parquet(f)
    C = pd.read_parquet(EXT / "strict" / "chars_raw.parquet")
    R = pd.read_parquet(EXT / "ratios" / "panel_ratios_dic.parquet").drop(columns=["cik", "sector", "ret"])
    MP = pd.read_parquet(EXT / "market_panel.parquet")[["date", "sec_id", "close_fin_mes"]]
    D = C.merge(R, on=["date", "sec_id"], how="left").merge(MP, on=["date", "sec_id"], how="left")
    # liquidez: mediana de $ negociados en los 3 meses que acaban en t-1
    B = pd.read_parquet(EXT / "daily_bars.parquet", columns=["date", "ticker", "close", "volume"])
    B["ym"] = B.date.dt.to_period("M")
    B["dv"] = B.close * B.volume
    adv = {}
    for ym in sorted(D.date.dt.to_period("M").unique()):
        w = B[(B.ym <= ym - 1) & (B.ym >= ym - 3)]
        adv[ym] = w.groupby("ticker").dv.median()
    D["adv"] = [adv[p].get(t, np.nan) for p, t in zip(D.date.dt.to_period("M"), D.sec_id)]
    tot = D.groupby("date").adv.transform("sum")
    D["adv_umbral"] = P["adv_min"] * tot / D.loc[D.date == D.date.max(), "adv"].sum()
    si = sic_inc(D.cik)
    D["sic"] = D.cik.map(lambda c: si.get(c, (np.nan, ""))[0])
    D["inc"] = D.cik.map(lambda c: si.get(c, (np.nan, ""))[1])
    D["sic2"] = (D.sic // 100).astype("Int64").astype(str)
    D["reit"] = D.sic == 6798
    D["extranjera"] = (D.inc != "") & ~D.inc.isin(US)
    D["U_B"] = (D.adv >= D.adv_umbral) & (D.close_fin_mes >= P["precio_min"]) & ~D.reit & ~D.extranjera
    dx = set(darwinex_tk().tk)
    D["U_A"] = D.sec_id.isin(dx)
    D.to_parquet(f)
    return D


def validate_rule(D):
    """Regla B frente a la lista real de Darwinex en el último mes (miembros S&P)."""
    g = D[D.date == D.date.max()]
    dx = set(darwinex_tk().tk)
    t = pd.crosstab(g.U_B.rename("regla_B"), g.sec_id.isin(dx).rename("en_darwinex"))
    motivos = g[~g.sec_id.isin(dx)].assign(
        motivo=lambda x: np.select([x.reit, x.extranjera, x.close_fin_mes < P["precio_min"], x.adv < x.adv_umbral],
                                   ["REIT", "extranjera", "precio", "liquidez"], "ninguno"))
    return t, motivos[["sec_id", "sic", "inc", "motivo"]]


# ---------------------------------------------------------------- señales S&P
def beta_vasicek(g, sm_daily):
    b, iv = g.Beta, g.IdioVol
    se2 = (iv / (sm_daily * np.sqrt(252))) ** 2
    m, v = b.mean(), b.var()
    bs = (v * b + se2 * m) / (v + se2)
    return bs.fillna(m if np.isfinite(m) else 1.0).fillna(1.0)


def industry(g):
    s2 = g.sic2.where(g.sic.notna(), "nan")
    n = s2.map(s2.value_counts())
    return s2.where(n >= 3, g.sector.fillna("Other"))


def sp_signals(D, ucol):
    ffd = pd.read_parquet(EXT / "ff_daily.parquet")
    smd = ffd.mkt.rolling(252).std().resample("ME").last()
    rows, sig, prev = [], {}, None
    for dt, g in D[D[ucol]].groupby("date"):
        g = g.set_index("sec_id")
        F = family_scores(g)
        sd = smd.asof(dt - pd.offsets.MonthEnd(1))
        g["beta_s"] = beta_vasicek(g, sd)
        ctrl = pd.DataFrame({"beta": crank(g.beta_s), "size": crank(g.ME).fillna(0),
                             "vol": crank(g.Variance).fillna(0)})
        Sx = residualize(F, ctrl, industry(g))
        sig[dt] = (Sx, F, g)
        gr = g.dropna(subset=["ret"])
        ic, fr, W = fam_stats(gr, Sx.loc[gr.index])
        to = W.sub(prev, fill_value=0).abs().sum() if prev is not None else W.abs().sum() * np.nan
        prev = W
        for fa in FAMS:
            rows.append((dt, fa, ic[fa], fr[fa], to[fa], gr.ret.std()))
    return pd.DataFrame(rows, columns=["date", "fam", "ic", "fr", "to", "sd_ret"]), sig


# ---------------------------------------------------------------- pesos bayesianos
def ewm_stats(x, hl):
    x = pd.Series(x).dropna().values
    if len(x) < 3:
        return np.nan, np.nan
    w = 0.5 ** (np.arange(len(x))[::-1] / hl)
    mu = np.sum(w * x) / w.sum()
    var = np.sum(w * (x - mu) ** 2) / w.sum()
    neff = w.sum() ** 2 / np.sum(w ** 2)
    return mu, np.sqrt(var / neff)


def cap_norm(w, cap):
    w = np.clip(w, 0, None)
    if w.sum() <= 0:
        return w
    w = w / w.sum()
    for _ in range(50):
        over = w > cap
        if not over.any():
            break
        ex = (w[over] - cap).sum()
        w[over] = cap
        free = ~over & (w > 0)
        if not free.any():
            break
        w[free] += ex * w[free] / w[free].sum()
    return w


def weights_path(S, C, cost_unit):
    """Pesos por familia revisados cada trimestre con información hasta la fecha."""
    Cp = C[C.date <= "2016-12-31"]
    ic_c = Cp.pivot(index="date", columns="fam", values="ic")[FAMS]
    prior = P["haircut"] * ic_c.mean()
    # v2: varianza de la media móvil menos su ruido de muestreo (var IC / 60)
    tau = np.sqrt((ic_c.rolling(60).mean().var() - ic_c.var() / 60).clip(lower=(0.25 * prior.abs()) ** 2))
    fr_c = Cp.pivot(index="date", columns="fam", values="fr")[FAMS]
    sig_cpz = LedoitWolf().fit(fr_c.loc["2007":].values).covariance_
    to_c = Cp.pivot(index="date", columns="fam", values="to")[FAMS].loc["2007":].mean()
    ic_s = S.pivot(index="date", columns="fam", values="ic")[FAMS]
    fr_s = S.pivot(index="date", columns="fam", values="fr")[FAMS]
    to_s = S.pivot(index="date", columns="fam", values="to")[FAMS]
    sd_s = S.groupby("date").sd_ret.first()
    sd_c = Cp.groupby("date").sd_ret.first().loc["2007":].mean()
    revs = [pd.Timestamp("2016-12-31")] + [d for d in ic_s.index if d.month in (3, 6, 9, 12)]
    out, diag = {}, []
    for r in revs:
        ics, frs = ic_s.loc[:r], fr_s.loc[:r]
        mu_ic, k = {}, {}
        for fa in FAMS:
            m, se = ewm_stats(ics[fa].values, P["hl"]) if len(ics) else (np.nan, np.nan)
            kk = 0.0 if not np.isfinite(se) else tau[fa] ** 2 / (tau[fa] ** 2 + se ** 2)
            mu_ic[fa] = kk * (m if np.isfinite(m) else 0) + (1 - kk) * prior[fa]
            k[fa] = kk
        mu_ic = pd.Series(mu_ic)
        sd = sd_s.loc[:r].tail(36).mean() if len(sd_s.loc[:r]) >= 12 else sd_c
        to = to_s.loc[:r].tail(12).mean().fillna(to_c) if len(to_s.loc[:r]) >= 12 else to_c
        mu = mu_ic * sd * 1.25 - to * cost_unit
        frw = frs.tail(P["sigma_ventana"])
        Sg = LedoitWolf().fit(frw.values).covariance_ if len(frw) >= P["sigma_min"] else sig_cpz
        w = cap_norm(np.linalg.solve(Sg, mu.clip(lower=0).values), P["cap_fam"])
        out[r] = pd.Series(w, index=FAMS)
        diag.append({"revision": r, **{f"w_{a}": b for a, b in out[r].items()},
                     **{f"k_{a}": b for a, b in k.items()}, **{f"ic_{a}": b for a, b in mu_ic.items()}})
    return pd.DataFrame(out).T, pd.DataFrame(diag), prior, tau


def vol_mult(fr, dt):
    h = fr.loc[:dt - pd.offsets.MonthEnd(1)]
    if len(h) < P["vol_ventana"] + 6:
        return pd.Series(1.0, index=FAMS)
    s6 = h.tail(P["vol_ventana"]).std()
    slt = h.tail(P["vol_lt"]).std()
    return (slt / s6).clip(*P["vol_mult"]).fillna(1.0)


# ---------------------------------------------------------------- cartera
def project(s, X):
    b, *_ = np.linalg.lstsq(X, s, rcond=None)
    return s - X @ b


def build_weights(s, g):
    sec = pd.get_dummies(g.sector.fillna("Other")).astype(float).values
    X = np.column_stack([sec, g.beta_s.values])
    w = project(s.values, X)
    for _ in range(20):
        w = w / np.abs(w).sum() * P["bruto"]
        if np.abs(w).max() <= P["cap_acc"] + 1e-9:
            break
        w = np.clip(w, -P["cap_acc"], P["cap_acc"])
        w = project(w, X)
    return pd.Series(w, index=g.index)


def value_timing(sig, dt):
    """Diferencial de valoración: log BEME medio Q5 - Q1, z frente a su historia previa."""
    spr = {}
    for d, (_, _, g) in sig.items():
        if d > dt:
            break
        b = np.log(g.BEME[g.BEME > 0])
        q = pd.qcut(b, 5, labels=False, duplicates="drop")
        spr[d] = b[q == 4].mean() - b[q == 0].mean()
    s = pd.Series(spr)
    if len(s) < 25:
        return 1.0
    z = (s.iloc[-1] - s.iloc[:-1].mean()) / s.iloc[:-1].std()
    return 1 + P["valor_timing"] * np.clip(z / 2, -1, 1)


def run_portfolio(sig, S, Wrev, vt=False, hs_fijo=None, swap=False):
    fr = S.pivot(index="date", columns="fam", values="fr")[FAMS]
    rows, wprev, wlog = [], None, {}
    for dt, (Sx, F, g) in sig.items():
        rv = Wrev.loc[:dt - pd.offsets.MonthEnd(1)]
        if rv.empty:
            continue
        wf = rv.iloc[-1] * vol_mult(fr, dt)
        if vt:
            wf["valor"] *= value_timing(sig, dt - pd.offsets.MonthEnd(1))
        s = (Sx[FAMS] * wf).sum(axis=1)
        if not np.isfinite(s).all() or s.abs().sum() == 0:
            continue
        w = build_weights(s, g)
        if wprev is not None:
            a = wprev.reindex(w.index)
            keep = a.notna() & ((w - a).abs() < P["banda"])
            w[keep] = a[keep]
        if "OTIS" in w.index and w["OTIS"] < 0:
            w["OTIS"] = 0.0
        dw = w.sub(wprev, fill_value=0) if wprev is not None else w.copy()
        px = g.close_fin_mes.reindex(dw.index)
        if hs_fijo == "CS":
            hs = (g.Spread.reindex(dw.index) / 2).clip(lower=P["hs_suelo"]).fillna(0.001)
        else:
            hs = pd.Series(P["hs_principal"] if hs_fijo is None else hs_fijo, index=dw.index)
        com = (P["comision"] / px).fillna(0.001)
        cost = (dw.abs() * (com + hs)).sum()
        r = g.ret.reindex(w.index).fillna(0)
        gross = (w * r).sum()
        days = dt.day
        sw = (w.clip(lower=0).sum() * P["swap_largo"] + (-w.clip(upper=0)).sum() * P["swap_corto"]) * days if swap else 0
        rows.append({"date": dt, "bruto": gross, "coste": cost, "swap": sw, "neto": gross - cost + sw,
                     "rotacion": dw.abs().sum(), "n_largo": (w > 0).sum(), "n_corto": (w < 0).sum(),
                     "beta_neta": (w * g.beta_s).sum(), "neta_dolar": w.sum(),
                     **{f"w_{a}": b for a, b in wf.items()}})
        wprev, wlog[dt] = w, w
    R = pd.DataFrame(rows).set_index("date")
    # escalado de la cartera por su volatilidad (6 m frente a 36 m), con información hasta t-1
    s6 = R.bruto.shift(1).rolling(P["vol_ventana"]).std()
    slt = R.bruto.shift(1).rolling(P["vol_lt"], min_periods=12).std()
    mlt = (slt / s6).clip(*P["vol_mult"]).fillna(1.0)
    R["mult"] = mlt
    R["neto_esc"] = mlt * (R.bruto + R.swap) - mlt * R.coste - (mlt.diff().abs().fillna(0) * P["bruto"] * 0.0005)
    return R, wlog


# ---------------------------------------------------------------- estadística
def sh(x):
    x = x.dropna()
    return x.mean() / x.std() * np.sqrt(12) if len(x) > 2 and x.std() > 0 else np.nan


def tt(x):
    x = x.dropna()
    return x.mean() / x.std() * np.sqrt(len(x)) if len(x) > 2 else np.nan


def profile(x):
    x = x.dropna()
    eq = (1 + x).cumprod()
    dd = eq / eq.cummax() - 1
    under, run = 0, 0
    for v in dd:
        run = run + 1 if v < 0 else 0
        under = max(under, run)
    return {"ret_mes_%": 100 * x.mean(), "meses_pos_%": 100 * (x > 0).mean(), "max_caida_%": 100 * dd.min(),
            "max_meses_bajo_max": under, **{f"ret_{y}_%": 100 * ((1 + x[str(y)]).prod() - 1) for y in sorted(set(x.index.year))}}


def factors():
    ff = pd.read_parquet(BASE / "factors_ff.parquet")
    aq = pd.read_parquet(BASE / "factors_aqr.parquet")
    F = ff[["Mkt-RF", "SMB", "HML", "RMW", "CMA", "UMD"]].join(aq[["BAB"]])
    F.index = F.index + pd.offsets.MonthEnd(0)
    return F


def decompose(series: dict, F):
    rows = []
    for name, s in series.items():
        for per, a, b in (("2018-2021", "2018", "2021"), ("2022-2026", "2022", "2026-11")):
            y = s.loc[a:b].dropna()
            X = F.reindex(y.index).dropna()
            y = y.loc[X.index]
            if len(y) < 24:
                continue
            res = sm.OLS(y, sm.add_constant(X)).fit(cov_type="HAC", cov_kwds={"maxlags": 3})
            rows.append({"serie": name, "periodo": per, "meses": len(y),
                         "alfa_anual_%": 1200 * res.params["const"], "t_alfa": res.tvalues["const"],
                         "R2": res.rsquared, **{f"b_{c}": res.params[c] for c in X.columns},
                         **{f"t_{c}": res.tvalues[c] for c in X.columns}})
    return pd.DataFrame(rows)


def deflated_sharpe(x, n_trials, var_sr_annual):
    x = x.dropna()
    T = len(x)
    sr = x.mean() / x.std()
    v = var_sr_annual / 12
    g = 0.5772156649
    sr0 = np.sqrt(v) * ((1 - g) * norm.ppf(1 - 1 / n_trials) + g * norm.ppf(1 - 1 / (n_trials * np.e)))
    den = np.sqrt(1 - skew(x) * sr + (kurtosis(x, fisher=False) - 1) / 4 * sr ** 2)
    return norm.cdf((sr - sr0) * np.sqrt(T - 1) / den), sr0 * np.sqrt(12)


# ---------------------------------------------------------------- main
def main():
    preregister()
    D = build_panel()
    t, mot = validate_rule(D)
    print("Validación regla B (nov-2026):\n", t, "\nmotivos de los S&P sin CFD:\n", mot.motivo.value_counts())
    mot.to_csv(RES / "p22_validacion_regla.csv", index=False)
    print("tamaño universo por año (media):\n", D.groupby(D.date.dt.year)[["U_B", "U_A"]].sum().div(12).round(0).T)

    C = prior_cpz()
    print("prior CPZ (IC medio x0,5):\n", (P["haircut"] * C[C.date <= "2016-12-31"].groupby("fam").ic.mean()).round(4).to_dict())
    cost_unit = (P["comision"] / D.close_fin_mes[D.U_B]).median() + P["hs_principal"]

    results, series, wpaths = {}, {}, {}
    for var, ucol, vt in (("principal", "U_B", False), ("A_lista_hoy", "U_A", False), ("VT", "U_B", True)):
        Sfam, sig = sp_signals(D, ucol)
        Wrev, diag, prior, tau = weights_path(Sfam, C, cost_unit)
        R, wlog = run_portfolio(sig, Sfam, Wrev, vt=vt)
        results[var], wpaths[var] = R, diag
        series[f"integrada_{var}_neto"] = R.neto_esc
        if var == "principal":
            Sfam.to_parquet(OUT / "familias_sp_principal.parquet")
            diag.to_csv(RES / "p22_pesos_familia.csv", index=False, float_format="%.4f")
            sens = {}
            for hs in (0.0, 0.0005, 0.001, "CS"):
                Rs, _ = run_portfolio(sig, Sfam, Wrev, hs_fijo=hs)
                sens["half_spread_CS" if hs == "CS" else f"half_spread_{int(hs*1e4)}pb"] = Rs.neto_esc
            Rs, _ = run_portfolio(sig, Sfam, Wrev, swap=True)
            sens["swaps_darwinex"] = Rs.neto_esc
            fr = Sfam.pivot(index="date", columns="fam", values="fr")[FAMS]
            for fa in FAMS:
                series[f"familia_limpia_{fa}"] = fr[fa]
            last_sig, last_W = sig, Wrev
        R.to_csv(RES / f"p22_cartera_{var}.csv", float_format="%.5f")

    # comparadores en el universo B
    DB = D[D.U_B].copy()
    pre = {}
    for c in m18.PRE:
        g_, to_ = m18.neutral_ls(DB, c, HYP.loc[c, "signo_esperado"] or 1)
        pre[c] = g_ - m18.COST * to_.fillna(to_.mean())
    series["p18_combinada_univB_neto"] = pd.DataFrame(pre).mean(axis=1)
    old = pd.read_parquet(EXT / "q5q1_neutral_2017_2026.parquet")
    if "COMBINADA" in old:
        series["p18_combinada_SP_bruto"] = old["COMBINADA"]
    for fa in ("valor", "rentabilidad"):
        DB[f"f_{fa}"] = DB.groupby("date", group_keys=False).apply(
            lambda g: pd.concat([crank(g[c]) * (HYP.loc[c, "signo_esperado"] or 1) for c in FAM[fa]], axis=1).mean(axis=1))
    lv = m18.neutral_ls(DB, "f_valor", 1)
    lr = m18.neutral_ls(DB, "f_rentabilidad", 1)
    series["mezcla_50_50_univB_neto"] = 0.5 * (lv[0] - m18.COST * lv[1].fillna(lv[1].mean())) + \
        0.5 * (lr[0] - m18.COST * lr[1].fillna(lr[1].mean()))

    # resumen
    rows = []
    for k, s in series.items():
        rows.append({"serie": k, "Sh_18_21": sh(s.loc["2018":"2021"]), "Sh_22_26": sh(s.loc[OOS0:OOS1]),
                     "t_22_26": tt(s.loc[OOS0:OOS1]), "Sh_22_24": sh(s.loc["2022":"2024"]),
                     "Sh_25_26": sh(s.loc["2025":OOS1]), "media_mes_22_26_%": 100 * s.loc[OOS0:OOS1].mean()})
    for k, s in sens.items():
        rows.append({"serie": f"principal_{k}", "Sh_18_21": sh(s.loc["2018":"2021"]), "Sh_22_26": sh(s.loc[OOS0:OOS1]),
                     "t_22_26": tt(s.loc[OOS0:OOS1]), "Sh_22_24": sh(s.loc["2022":"2024"]),
                     "Sh_25_26": sh(s.loc["2025":OOS1]), "media_mes_22_26_%": 100 * s.loc[OOS0:OOS1].mean()})
    T = pd.DataFrame(rows)
    T.to_csv(RES / "p22_resumen.csv", index=False, float_format="%.3f")
    print(T.round(2).to_string(index=False))

    Rp = results["principal"]
    for var, R in results.items():
        print(var, "bruto Sh 22-26", round(sh(R.bruto.loc[OOS0:OOS1]), 2), "| coste anual %",
              round(1200 * R.coste.loc[OOS0:OOS1].mean(), 2), "| rotación mes", round(R.rotacion.loc[OOS0:OOS1].mean(), 2),
              "| n largo/corto", round(R.n_largo.mean()), round(R.n_corto.mean()),
              "| beta neta media", round(R.beta_neta.mean(), 3))

    # descomposición
    F = factors()
    dec = decompose({**{k: v for k, v in series.items()}, "integrada_principal_bruto": Rp.bruto}, F)
    dec.to_csv(RES / "p22_descomposicion.csv", index=False, float_format="%.3f")
    print(dec[["serie", "periodo", "alfa_anual_%", "t_alfa", "R2", "b_Mkt-RF", "b_SMB", "b_HML", "b_RMW", "b_CMA", "b_UMD", "b_BAB"]]
          .round(2).to_string(index=False))

    # perfil mensual y Sharpe deflactado
    prof = pd.DataFrame({k: profile(s.loc[OOS0:OOS1]) for k, s in series.items() if not k.startswith("familia")}).T
    prof.to_csv(RES / "p22_perfil_mensual.csv", float_format="%.2f")
    print(prof.round(1).to_string())
    p16 = pd.read_csv(RES / "p16_q5q1_neutral_sharpe.csv", index_col=0)
    vsr = p16.filter(like="Sharpe").stack().var()
    for n in (50, 500):
        d, thr = deflated_sharpe(Rp.neto_esc.loc[OOS0:OOS1], n, vsr)
        print(f"DSR principal 2022-26 con N={n}: {d:.3f} (umbral Sharpe anual {thr:.2f})")
        d, thr = deflated_sharpe(Rp.neto_esc.loc["2018":OOS1], n, vsr)
        print(f"DSR principal 2018-26 con N={n}: {d:.3f}")

    # gráfico
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    for k in ("integrada_principal_neto", "integrada_A_lista_hoy_neto", "integrada_VT_neto",
              "p18_combinada_univB_neto", "mezcla_50_50_univB_neto"):
        s = series[k].loc["2017":OOS1].fillna(0)
        ax[0].plot((1 + s).cumprod(), label=k.replace("_neto", ""))
    ax[0].axvline(pd.Timestamp("2022-01-01"), color="grey", ls="--", lw=0.8)
    ax[0].set_title("Valor acumulado neto (1 = ene-2017)")
    ax[0].legend(fontsize=7)
    W = Rp.filter(like="w_")
    W.columns = [c[2:] for c in W.columns]
    W.div(W.sum(axis=1), axis=0).plot.area(ax=ax[1], lw=0, colormap="tab10")
    ax[1].set_title("Peso relativo por familia (tras escalado por volatilidad)")
    ax[1].legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG / "p22_integrado.png", dpi=130)

    # cartera objetivo con la última información disponible (demostración de la operativa)
    dt = max(last_sig)
    Sx, Fm, g = last_sig[dt]
    wf = last_W.iloc[-1] * vol_mult(Sfam.pivot(index="date", columns="fam", values="fr")[FAMS], dt)
    w = build_weights((Sx[FAMS] * wf).sum(axis=1), g)
    dx = darwinex_tk().set_index("tk")
    out = pd.DataFrame({"peso": w, "en_darwinex": w.index.isin(dx.index),
                        "simbolo_darwinex": dx.asset.reindex(w.index).values})
    out = out[out.peso.abs() > 1e-6].sort_values("peso")
    out.to_csv(RES / "p22_cartera_objetivo_ultima.csv", float_format="%.5f")
    print(f"cartera objetivo para el mes {dt.date()}: {len(out)} posiciones, {(~out.en_darwinex).sum()} sin CFD")


if __name__ == "__main__":
    main()
