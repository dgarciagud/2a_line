"""Fase 3: régimen (solo con hipótesis previa).

Hipótesis prerregistradas (antes de mirar los datos de esta fase):
  H1  momentum[r12_2]: la prima es mayor tras mercados alcistas (estado de
      mercado = retorno de 24 meses, gamma > 0; Cooper, Gutierrez y Hameed, 2004)
      y menor con volatilidad de mercado alta (gamma < 0; Daniel y Moskowitz, 2016).
  H2  short_term_reversal[ST_REV]: la prima de reversión es mayor con
      volatilidad alta y con dispersión transversal alta (gamma > 0; Nagel, 2012).
  H3  low_risk[D2P]: la prima de bajo riesgo es menor cuando el diferencial de
      crédito BAA-AAA es alto (restricciones de financiación; gamma < 0;
      Frazzini y Pedersen, 2014).
  momentum[SUV] (3.º en importancia MDA) no tiene hipótesis de régimen -> se omite.

Variables R(t), conocidas en la fecha de formación t (todas financieras, sin
revisiones): volatilidad realizada diaria del mercado en el mes t, retorno
acumulado del mercado en 24 meses, dispersión transversal de los retornos del
mes t, diferencial BAA-AAA. z-score expansivo solo con el pasado (mín. 120 m),
winsorizado a ±3.

Paso 1 (filtro): b(t+1) = a + gamma R(t), errores NW; referencia de azar con 500
sombras circulares de R (desplazamiento >= 36 meses).
Paso 2 (si hay indicio): M1 (ridge sobre compuestos) vs M3 (M1 + compuesto x R)
en los mismos folds, mismos hiperparámetros; ΔIC con t NW, sombras circulares,
estabilidad por años y Sharpe neto frente a M1 y a M0 (M1 escalado por volatilidad).
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import FIG, PROC, SEED, TAB, log_trial, nw_ols, nw_tstat, sharpe
from wf import decile_ls, ic_series, walk_forward

HYPS = [  # (característica ancla del cluster, variable, signo esperado de gamma, referencia)
    # El cluster se identifica por la característica ancla de la hipótesis (r12_2
    # para momentum, ST_REV para reversión, Beta para bajo riesgo/BAB), así la
    # hipótesis no depende de la etiqueta que reciba el cluster en cada universo.
    ("r12_2", "mkt_state", +1, "Cooper, Gutierrez y Hameed (2004)"),
    ("r12_2", "mkt_vol", -1, "Daniel y Moskowitz (2016)"),
    ("ST_REV", "mkt_vol", +1, "Nagel (2012)"),
    ("ST_REV", "disp", +1, "Nagel (2012)"),
    ("Beta", "credit", -1, "Frazzini y Pedersen (2014)"),
]


def resolve_hyps(cl):
    """Traduce cada hipótesis a su cluster; solo se contrastan los supervivientes."""
    memb = {c: k for k, m in cl["clusters"].items() for c in m}
    out, skipped = [], []
    for anchor, v, s, ref in HYPS:
        k = memb.get(anchor)
        (out if k in cl["survivors"] else skipped).append((k or f"(sin cluster: {anchor})", v, s, ref))
    return out, skipped
N_CIRC_FILTER, MIN_SHIFT = 500, 36
N_CIRC_MODEL = 20


def expanding_z(s: pd.Series, min_periods=120) -> pd.Series:
    mu = s.expanding(min_periods).mean()
    sd = s.expanding(min_periods).std()
    return ((s - mu) / sd).clip(-3, 3)


def build_regimes(comp: pd.DataFrame) -> pd.DataFrame:
    d = pd.read_parquet(PROC / "ff_daily.parquet")
    vol = d.mktret.groupby(pd.Grouper(freq="ME")).std() * np.sqrt(21)
    F = pd.read_parquet(PROC / "factors_ff.parquet")
    mret = F["Mkt-RF"] + F["RF"]
    state = np.exp(np.log1p(mret).rolling(24).sum()) - 1
    cred = pd.read_parquet(PROC / "fred_credit.parquet")["credit_spread"]
    # dispersión del mes t = desviación de los retornos realizados en t (rdate = t)
    disp = comp.groupby("rdate")["ret"].std()
    R = pd.DataFrame({"mkt_vol": vol, "mkt_state": state, "credit": cred, "disp": disp})
    R.index.name = "date"
    Z = R.apply(expanding_z)
    Z.to_parquet(PROC / "regimes_z.parquet")
    R.to_parquet(PROC / "regimes_raw.parquet")
    return Z


def b_series(comp, col):
    """Pendiente transversal mensual del retorno desmediado (en %) sobre el compuesto."""
    g = comp.groupby("rdate")
    return g[[col, "ret_dm"]].apply(lambda x: 100 * np.cov(x[col], x.ret_dm)[0, 1] / x[col].var())


def circ_shift(x: np.ndarray, rng, n, min_shift):
    T = len(x)
    ks = rng.integers(min_shift, T - min_shift, size=n)
    return ks, [np.roll(x, k) for k in ks]


def main():
    rng = np.random.default_rng(SEED)
    cl = json.load(open(PROC / "clusters.json"))
    surv = cl["survivors"]
    comp = pd.read_parquet(PROC / "composites.parquet")
    comp = comp.sort_values(["rdate", "permno"]).reset_index(drop=True)
    Z = build_regimes(comp)
    disc = comp[(comp.rdate >= "1967-01-01") & (comp.rdate <= "2003-12-31")].reset_index(drop=True)

    # ---------------- Paso 1: filtro b(t) ----------------
    rows = []
    bs = {}
    hyps, skipped = resolve_hyps(cl)
    for k, v, _, ref in skipped:
        print(f"Hipótesis no contrastable: {k} x {v} ({ref}): el cluster no supera el clustered MDA")
    pd.DataFrame(skipped, columns=["cluster", "R", "signo_esperado", "referencia"]).to_csv(
        TAB / "f3_hipotesis_no_contrastables.csv", index=False)
    for c, v, s_exp, ref in hyps:
        if c not in bs:
            bs[c] = b_series(disc, c)
        b = bs[c]
        Rv = Z[v].copy()
        Rv.index = Rv.index + pd.offsets.MonthEnd(1)  # R medido en t-1 -> retorno del mes t
        dd = pd.concat([b.rename("b"), Rv.rename("R")], axis=1, join="inner").dropna()
        r = nw_ols(dd.b, dd[["R"]])
        g, t = r.params["R"], r.tvalues["R"]
        # sombras circulares de R
        _, shads = circ_shift(dd.R.values, rng, N_CIRC_FILTER, MIN_SHIFT)
        t_sh = np.array([nw_ols(dd.b.values, sh.reshape(-1, 1)).tvalues[1] for sh in shads])
        pct = (s_exp * t_sh < s_exp * t).mean()
        # terciles con cortes solo del pasado
        q1 = dd.R.expanding(120).quantile(1 / 3).shift(1)
        q2 = dd.R.expanding(120).quantile(2 / 3).shift(1)
        terc = np.where(dd.R <= q1, "bajo", np.where(dd.R <= q2, "medio", "alto"))
        terc = pd.Series(terc, index=dd.index)[q1.notna()]
        bt = dd.b[q1.notna()]
        tt = bt.groupby(terc).agg(["mean", lambda x: x.mean() / x.std() * np.sqrt(12), "min"])
        rows.append({"cluster": c, "R": v, "signo_esperado": s_exp, "referencia": ref,
                     "gamma_%": g, "t_NW": t, "percentil_vs_sombras": pct, "T": len(dd),
                     "b_medio_bajo": tt.loc["bajo", "mean"] if "bajo" in tt.index else np.nan,
                     "b_medio_alto": tt.loc["alto", "mean"] if "alto" in tt.index else np.nan,
                     "peor_mes_alto": tt.loc["alto", "min"] if "alto" in tt.index else np.nan,
                     "indicio": bool((np.sign(t) == s_exp and abs(t) >= 2) or pct >= 0.95)})
    F1 = pd.DataFrame(rows)
    F1.to_csv(TAB / "f3_filtro_regimen.csv", index=False, float_format="%.4f")
    print(F1.round(3).to_string())

    fig, axes = plt.subplots(1, len(bs), figsize=(5 * len(bs), 3.5))
    for ax, (c, b) in zip(np.atleast_1d(axes), bs.items()):
        ax.plot(b.index, b.cumsum(), lw=1)
        ax.set_title(f"Σ b(t) · {c}", fontsize=9); ax.axhline(0, color="k", lw=.5)
    fig.tight_layout(); fig.savefig(FIG / "f3_b_acumulado.png", dpi=120)

    # ---------------- Paso 2: M1 vs M3 ----------------
    cand = F1[F1.indicio]
    if cand.empty:
        print("Sin indicios: la fase de régimen termina aquí (se documenta).")
        return
    feats = surv
    ridge_alpha = 1e4  # mismos hiperparámetros para M1 y M3 (fijados a priori)
    pred1, _ = walk_forward(disc, feats, "ridge", 1977, 2003, fixed_params=ridge_alpha, verbose=False)
    ic1 = ic_series(disc, pred1)
    ls1 = decile_ls(disc, pred1)
    # M0: M1 escalado por volatilidad (vol objetivo = vol de M1, ventana de 6 meses, solo pasado)
    vol6 = ls1.net.rolling(6).std().shift(1)
    m0 = (ls1.net * (ls1.net.std() / vol6)).dropna()
    rows = []
    for _, h in cand.iterrows():
        c, v = h.cluster, h.R
        form = (disc.rdate - pd.offsets.MonthEnd(1)).values  # fecha de formación = cierre de t-1
        Rv = Z[v].reindex(form).values  # R conocido al formar la cartera (sin look-ahead)
        X = disc.copy()

        def run(rvec, tag):
            X["inter"] = X[c].values * np.nan_to_num(rvec)
            p, _ = walk_forward(X, feats + ["inter"], "ridge", 1977, 2003, fixed_params=ridge_alpha, verbose=False)
            return p
        pred3 = run(Rv, "real")
        ic3 = ic_series(disc, pred3)
        d_ic = (ic3 - ic1).dropna()
        m, t, _ = nw_tstat(d_ic)
        # sombras circulares del régimen (por meses)
        Rm = Z[v].reindex(pd.DatetimeIndex(sorted(pd.unique(form))))
        ks, _ = circ_shift(Rm.values, rng, N_CIRC_MODEL, MIN_SHIFT)
        sh_means = []
        for k in ks:
            Rs = pd.Series(np.roll(Rm.values, k), index=Rm.index).reindex(form).values
            sh_means.append((ic_series(disc, run(Rs, "shadow")) - ic1).mean())
        p95 = np.percentile(sh_means, 95)
        yrs = d_ic.groupby(d_ic.index.year).mean()
        ls3 = decile_ls(disc, pred3)
        name = f"F3_M3_{c}_x_{v}"
        log_trial(name, "F3_regimen", ls3.net, {"cluster": c, "R": v})
        rows.append({"cluster": c, "R": v, "ΔIC_medio": m, "t_NW_ΔIC": t,
                     "p95_sombras_circ": p95, "> p95": m > p95,
                     "años_con_mejora": f"{(yrs > 0).sum()}/{len(yrs)}",
                     "estable": (yrs > 0).mean() > 0.5,
                     "Sharpe_neto_M1": sharpe(ls1.net), "Sharpe_neto_M3": sharpe(ls3.net),
                     "Sharpe_neto_M0_volescalado": sharpe(m0),
                     "IC_M1": ic1.mean(), "IC_M3": ic3.mean()})
        print(rows[-1])
    T = pd.DataFrame(rows)
    T["ACEPTADO"] = (T.t_NW_ΔIC >= 2) & T["> p95"] & T.estable & \
        (T.Sharpe_neto_M3 > T.Sharpe_neto_M1) & (T.Sharpe_neto_M3 > T.Sharpe_neto_M0_volescalado)
    T.to_csv(TAB / "f3_M1_vs_M3.csv", index=False, float_format="%.4f")
    log_trial("F3_M1_ridge_compuestos_alpha1e4", "F3_regimen", ls1.net, {"feats": feats})
    log_trial("F3_M0_M1_volescalado", "F3_regimen", m0, {})
    json.dump({"aceptados": T[T.ACEPTADO][["cluster", "R"]].values.tolist()},
              open(PROC / "regimes_accepted.json", "w"))
    print(T.round(4).to_string())


if __name__ == "__main__":
    main()
