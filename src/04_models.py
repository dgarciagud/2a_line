"""Fase 4: modelo conjunto y valor incremental (descubrimiento, OOS 1977-2003).

Etapas (se cachean en data/processed/preds_disc.parquet):
  fm     Fama-MacBeth multivariante (compuestos + controles), en muestra.
  ladder Escalera OOS sobre los compuestos supervivientes:
         FM-Lewellen -> OLS agrupada ponderada -> ridge -> LightGBM
         (+ random forest y EBM, comparación pedida en 2.A).
  chars  Modelos sobre las 46 características (ridge, LightGBM) -> catálogo SHAP.
  loo    Valor de cada cluster: ridge y LightGBM con y sin el cluster (ΔIC, t NW).
  shap   SHAP por subperiodo (LightGBM con 3 sombras por permutación).
  eval   Carteras long-short por deciles (bruto/neto, turnover, mitad grande),
         spanning FF5+UMD, registro de intentos, DSR y PBO.
Uso: python 04_models.py [etapa ...]   (sin argumentos: todas)
"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import (CHARS, FIG, PROC, SEED, TAB, TRIALS_CSV, TRIALS_RET, deflated_sharpe,
                    effective_n_trials, load_panel, log_trial, nw_tstat, pbo_cscv, rank_std, sharpe)
from hypotheses import HYP
from wf import decile_ls, ic_series, spanning, summarize, walk_forward

FIRST, LAST = 1977, 2003
PRED = PROC / "preds_disc.parquet"
INFO = PROC / "wf_info_disc.json"
CONTROLS = ["LME", "BEME", "OP", "Investment", "r12_2", "ST_REV"]
SUBPERIODS = [(1977, 1981), (1982, 1986), (1987, 1991), (1992, 1996), (1997, 2000), (2001, 2003)]
SHADOW_SRC = ["r12_2", "BEME", "OP"]


def load_data():
    cl = json.load(open(PROC / "clusters.json"))
    comp = pd.read_parquet(PROC / "composites.parquet")
    panel = load_panel(None, cols=CHARS + ["permno", "ret", "y_rank", "w_t", "ret_dm"])
    key = ["rdate", "permno"]
    comp = comp.sort_values(key).reset_index(drop=True)
    panel = panel.sort_values(key).reset_index(drop=True)
    assert (comp.permno.values == panel.permno.values).all()
    df = pd.concat([comp, panel[CHARS]], axis=1)
    rng = np.random.default_rng(SEED + 1)
    for i, s in enumerate(SHADOW_SRC):  # sombras de características (permutación dentro de fecha)
        df[f"sh_{s}"] = df.groupby("rdate")[s].transform(lambda x: rng.permutation(x.values)).astype("float32")
    disc = df[(df.rdate >= "1967-01-01") & (df.rdate <= "2003-12-31")].reset_index(drop=True)
    return cl, df, disc


def save_pred(name, pred, info):
    P = pd.read_parquet(PRED) if PRED.exists() else pd.DataFrame(index=pred.index)
    P[name] = pred.values
    P.to_parquet(PRED)
    I = json.load(open(INFO)) if INFO.exists() else {}
    I[name] = info
    json.dump(I, open(INFO, "w"), indent=0, default=str)


# ---------------------------------------------------------------------------
def stage_fm(cl, disc):
    """FM multivariante: compuestos (sin los miembros que son controles) + controles."""
    clusters, signs = cl["clusters"], cl["signs"]
    X = pd.DataFrame({"rdate": disc.rdate})
    used = {}
    for k in cl["survivors"]:
        mem = [c for c in clusters[k] if c not in CONTROLS]
        if not mem:
            continue  # el cluster ES un control (replicación pura)
        X[k] = sum(signs[c] * disc[c].values for c in mem) / len(mem)
        X[k] = X.groupby("rdate")[k].transform(rank_std)
        used[k] = mem
    for c in CONTROLS:
        X["ctl_" + c] = disc.groupby("rdate")[c].transform(rank_std)
    rows = []
    for dep, ylab in [("ret_dm", "ret_%"), ("y_rank", "rango")]:
        for spec, cols in [("solo controles", [c for c in X.columns if c.startswith("ctl_")]),
                           ("controles + compuestos", [c for c in X.columns if c != "rdate"])]:
            coefs = []
            for d, idx in X.groupby("rdate").groups.items():
                A = np.column_stack([np.ones(len(idx)), X.loc[idx, cols].values])
                y = disc.loc[idx, dep].values * (100 if dep == "ret_dm" else 1)
                coefs.append(np.linalg.lstsq(A, y, rcond=None)[0][1:])
            C = pd.DataFrame(coefs, columns=cols)
            for c in cols:
                m, t, _ = nw_tstat(C[c])
                rows.append({"dependiente": ylab, "especificacion": spec, "variable": c,
                             "coef_medio": m, "t_NW": t,
                             "miembros": ", ".join(used.get(c, [c.replace("ctl_", "")]))})
    T = pd.DataFrame(rows)
    T.to_csv(TAB / "f4_fama_macbeth_multivariante.csv", index=False, float_format="%.4f")
    print(T.pivot_table(index="variable", columns=["dependiente", "especificacion"], values="t_NW").round(2))


def stage_ladder(cl, disc):
    feats = cl["survivors"]
    for m in ["fm", "wols", "ridge", "lgbm", "rf"]:
        print("== escalera", m, flush=True)
        p, info = walk_forward(disc, feats, m, FIRST, LAST)
        save_pred(f"comp_{m}", p, info)
    # EBM solo si LightGBM supera claramente a OLS agrupada y a ridge (regla del usuario).
    # Nota: en la ejecución documentada el EBM sobre compuestos se calculó antes de fijar
    # esta regla; se conserva como intento en el registro (DSR/PBO) pero no se reporta.
    g = gate_for(disc, pd.read_parquet(PRED), "comp")
    print("Puerta EBM (compuestos):", g, flush=True)
    if g["usar_EBM"]:
        p, info = walk_forward(disc, feats, "ebm", FIRST, LAST)
        save_pred("comp_ebm", p, info)


def stage_chars(cl, disc):
    for m in ["ridge", "lgbm"]:
        print("== 46 características", m, flush=True)
        p, info = walk_forward(disc, CHARS, m, FIRST, LAST)
        save_pred(f"char46_{m}", p, info)


def gate_for(disc, P, prefix):
    """Puerta EBM: LightGBM claramente mejor (t NW >= 2) que OLS agrupada y que ridge."""
    pr = lambda c: pd.Series(P[c].values, index=disc.index)
    ic_l = ic_series(disc, pr(f"{prefix}_lgbm"))
    out = {}
    for lin in ["wols", "ridge"]:
        d = (ic_l - ic_series(disc, pr(f"{prefix}_{lin}"))).dropna()
        out[f"t_lgbm_vs_{lin}"] = float(nw_tstat(d)[1])
    out["usar_EBM"] = bool(all(v >= 2 for v in out.values()))
    return out


def stage_chars_ebm(cl, disc):
    """OLS agrupada sobre las 46 y, SOLO si la puerta se cumple, EBM sobre las 46."""
    P = pd.read_parquet(PRED)
    if "char46_wols" not in P:
        p, info = walk_forward(disc, CHARS, "wols", FIRST, LAST)
        save_pred("char46_wols", p, info)
        P = pd.read_parquet(PRED)
    g = gate_for(disc, P, "char46")
    print("Puerta EBM (46 características):", g, flush=True)
    if g["usar_EBM"] and "char46_ebm" not in P:
        p, info = walk_forward(disc, CHARS, "ebm", FIRST, LAST)
        save_pred("char46_ebm", p, info)


def modal_params(name):
    I = json.load(open(INFO))[name]
    ps = [json.dumps(v["params"], sort_keys=True) for v in I.values()]
    return json.loads(max(set(ps), key=ps.count))


def stage_loo(cl, disc):
    feats = cl["survivors"]
    alpha = modal_params("comp_ridge")["alpha"]
    lgbp = modal_params("comp_lgbm")
    json.dump({"ridge_alpha": alpha, "lgbm": lgbp}, open(PROC / "frozen_params_comp.json", "w"))
    for k in feats:
        fk = [f for f in feats if f != k]
        p, info = walk_forward(disc, fk, "ridge", FIRST, LAST, fixed_params=alpha, verbose=False)
        save_pred(f"loo_ridge_{k}", p, info)
        p, info = walk_forward(disc, fk, "lgbm", FIRST, LAST, fixed_params=lgbp, verbose=False)
        save_pred(f"loo_lgbm_{k}", p, info)
        print("loo", k, flush=True)
    # referencia con los mismos hiperparámetros fijos (para un ΔIC limpio)
    p, info = walk_forward(disc, feats, "ridge", FIRST, LAST, fixed_params=alpha, verbose=False)
    save_pred("loo_ridge_FULL", p, info)
    p, info = walk_forward(disc, feats, "lgbm", FIRST, LAST, fixed_params=lgbp, verbose=False)
    save_pred("loo_lgbm_FULL", p, info)


def shap_table(fitted, disc, feats, shadows, tag, n_per_year=6000):
    import shap
    rng = np.random.default_rng(SEED)
    years = disc.rdate.dt.year.values
    recs = []
    for Y, m in fitted.items():
        idx = np.flatnonzero(years == Y)
        idx = rng.choice(idx, size=min(n_per_year, len(idx)), replace=False)
        X = disc.loc[idx, feats + shadows].values.astype(np.float32)
        sv = shap.TreeExplainer(m.m.booster_).shap_values(X)
        for j, f in enumerate(feats + shadows):
            recs.append(pd.DataFrame({"year": Y, "feature": f, "x": X[:, j], "shap": sv[:, j]}))
    S = pd.concat(recs, ignore_index=True)
    S.to_parquet(PROC / f"shap_{tag}.parquet")
    return S


def shap_stability(S, feats, shadows, tag, sign_hyp=None):
    rows = []
    sp_lab = {y: f"{a}-{b}" for a, b in SUBPERIODS for y in range(a, b + 1)}
    S = S.copy()
    S["sp"] = S.year.map(sp_lab)
    for f in feats + shadows:
        s = S[S.feature == f]
        per = []
        for sp, g in s.groupby("sp"):
            dec = pd.qcut(g.x.rank(method="first"), 10, labels=False)
            prof = g.groupby(dec).shap.mean()
            rho = pd.Series(prof.values).corr(pd.Series(range(len(prof))), method="spearman")
            per.append({"sp": sp, "rho_bins": rho, "sign": np.sign(rho),
                        "mean_abs": g.shap.abs().mean(), "slope": np.polyfit(g.x, g.shap, 1)[0]})
        P = pd.DataFrame(per)
        rows.append({"feature": f, "mean_abs_shap": s.shap.abs().mean(),
                     "signo_global": np.sign(P.rho_bins.mean()),
                     "subperiodos_mismo_signo": int((P.sign == np.sign(P.rho_bins.mean())).sum()),
                     "subperiodos_monotonos(|rho|>=0.9)": int((P.rho_bins.abs() >= 0.9).sum()),
                     "rho_bins_min_abs": P.rho_bins.abs().min(),
                     **{f"rho_{r.sp}": r.rho_bins for r in P.itertuples()}})
    T = pd.DataFrame(rows).set_index("feature")
    nsp = len(SUBPERIODS)
    p95 = np.percentile(S[S.feature.isin(shadows)].groupby(["feature", "sp"]).shap.apply(
        lambda x: x.abs().mean()).values, 95) if shadows else 0
    T["p95_sombras_mean_abs"] = p95
    T["supera_sombras"] = T.mean_abs_shap > p95
    T["ROBUSTO"] = (T.subperiodos_mismo_signo == nsp) & (T["subperiodos_monotonos(|rho|>=0.9)"] == nsp) & T.supera_sombras
    T.loc[T.index.isin(shadows), "ROBUSTO"] = False
    if sign_hyp is not None:
        T["signo_hipotesis"] = [sign_hyp.get(f, np.nan) for f in T.index]
        T["coincide_hipotesis"] = (T.signo_hipotesis == 0) | (T.signo_global == T.signo_hipotesis)
    T = T.sort_values("mean_abs_shap", ascending=False)
    T.to_csv(TAB / f"f4_shap_estabilidad_{tag}.csv", float_format="%.5f")
    return T


def plot_shap(S, feats, tag, title, ncol=5):
    sp_lab = {y: f"{a}-{b}" for a, b in SUBPERIODS for y in range(a, b + 1)}
    S = S[S.feature.isin(feats)].copy()
    S["sp"] = S.year.map(sp_lab)
    n = len(feats)
    nr = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nr, ncol, figsize=(3.4 * ncol, 2.7 * nr), squeeze=False)
    cmap = plt.get_cmap("viridis", len(SUBPERIODS))
    for ax, f in zip(axes.flat, feats):
        s = S[S.feature == f]
        for i, (sp, g) in enumerate(s.groupby("sp")):
            dec = pd.qcut(g.x.rank(method="first"), 10, labels=False)
            prof = g.groupby(dec).agg(x=("x", "mean"), y=("shap", "mean"))
            ax.plot(prof.x, prof.y, marker="o", ms=2, lw=1, color=cmap(i), label=sp)
        ax.axhline(0, color="k", lw=0.4)
        ax.set_title(f, fontsize=9); ax.tick_params(labelsize=7)
    for ax in axes.flat[n:]:
        ax.axis("off")
    axes.flat[0].legend(fontsize=6)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(FIG / f"f4_shap_{tag}.png", dpi=110)


def stage_shap(cl, disc):
    sign_hyp = HYP.signo_esperado.to_dict()
    sign_hyp.update({k: 1 for k in cl["clusters"]})  # compuestos ya orientados (+)
    # (a) compuestos + 3 compuestos sombra
    feats = cl["survivors"]
    sh = ["shadow1", "shadow2", "shadow3"]
    lgbp = json.load(open(PROC / "frozen_params_comp.json"))["lgbm"]
    _, _, fitted = walk_forward(disc, feats + sh, "lgbm", FIRST, LAST, fixed_params=lgbp,
                                keep_models=True, verbose=False)
    S = shap_table(fitted, disc, feats, sh, "comp")
    T = shap_stability(S, feats, sh, "comp", sign_hyp)
    print(T.iloc[:, :6].round(4))
    plot_shap(S, feats + sh, "comp", "Fase 4 · Dependencia SHAP (LightGBM sobre compuestos) por subperiodo, 1977–2003")
    # (b) 46 características + 3 sombras
    sh = [f"sh_{s}" for s in SHADOW_SRC]
    lgbp46 = modal_params("char46_lgbm")
    json.dump({"lgbm": lgbp46, "ridge_alpha": modal_params("char46_ridge")["alpha"]},
              open(PROC / "frozen_params_char46.json", "w"))
    _, _, fitted = walk_forward(disc, CHARS + sh, "lgbm", FIRST, LAST, fixed_params=lgbp46,
                                keep_models=True, verbose=False)
    S = shap_table(fitted, disc, CHARS, sh, "char46", n_per_year=4000)
    T = shap_stability(S, CHARS, sh, "char46", sign_hyp)
    print(T.iloc[:, :6].round(4).to_string())
    top = list(T.index[:20])
    plot_shap(S, top, "char46", "Fase 4 · Dependencia SHAP de las 20 variables más importantes (LightGBM, 46 características)")
    # signo del coeficiente ridge por año (46 características)
    ridge_signs(disc)


def ridge_signs(disc):
    from wf import ridge_fit
    alpha = json.load(open(PROC / "frozen_params_char46.json"))["ridge_alpha"]
    years = disc.rdate.dt.year.values
    B = {}
    for Y in range(FIRST, LAST + 1):
        tr = (years >= Y - 10) & (years <= Y - 1)
        last = disc.rdate[tr].max()
        tr &= (disc.rdate != last).values
        B[Y] = ridge_fit(disc.loc[tr, CHARS].values, disc.loc[tr, "y_rank"].values, disc.loc[tr, "w_t"].values, alpha)[1:]
    B = pd.DataFrame(B, index=CHARS).T
    out = pd.DataFrame({"coef_medio": B.mean(), "años_signo_pos": (B > 0).sum(), "años": len(B)})
    out["signo_constante"] = (out.años_signo_pos == 0) | (out.años_signo_pos == out.años)
    out.to_csv(TAB / "f4_ridge46_signos_por_año.csv", float_format="%.5f")


# ---------------------------------------------------------------------------
def stage_eval(cl, disc):
    P = pd.read_parquet(PRED)
    big = disc.LME > 0  # mitad grande (proxy de la versión ponderada por capitalización)
    rows, ics, lss = [], {}, {}
    names = {"comp_fm": "1 FM-Lewellen (compuestos)", "comp_wols": "2 OLS agrupada (compuestos)",
             "comp_ridge": "3 Ridge (compuestos)", "comp_lgbm": "4 LightGBM (compuestos)",
             "comp_rf": "Random forest (compuestos)", "comp_ebm": "EBM (compuestos)",
             "char46_wols": "OLS agrupada (46 características)",
             "char46_ridge": "Ridge (46 características)", "char46_lgbm": "LightGBM (46 características)",
             "char46_ebm": "EBM (46 características)"}
    for col, lab in names.items():
        if col not in P:
            continue
        pr = pd.Series(P[col].values, index=disc.index)
        ic = ic_series(disc, pr)
        ls = decile_ls(disc, pr)
        lsb = decile_ls(disc, pr, mask=big)
        ics[col], lss[col] = ic, ls
        r = summarize(lab, ic, ls)
        r["Sharpe_neto_mitad_grande"] = sharpe(lsb.net)
        r["LS_mitad_grande_%mes"] = 100 * lsb.gross.mean()
        sp = spanning(ls.net)
        r.update({"alfa_FF5+UMD_%mes(neto)": sp["alpha_%mes"], "t_alfa": sp["t_alpha"], "R2_spanning": sp["R2"]})
        sp2 = spanning(lsb.net)
        r.update({"alfa_mitad_grande": sp2["alpha_%mes"], "t_alfa_mitad_grande": sp2["t_alpha"]})
        rows.append(r)
        log_trial(f"F4_{col}", "F4_modelos", ls.net, {"modelo": lab})
        log_trial(f"F4_{col}_big", "F4_modelos", lsb.net, {"modelo": lab + " mitad grande"})
        pd.DataFrame({"ic": ic}).join(ls).to_parquet(PROC / f"oos_{col}.parquet")
    T = pd.DataFrame(rows).set_index("modelo")
    T.to_csv(TAB / "f4_escalera_y_carteras.csv", float_format="%.4f")
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(T.round(3))

    # ΔIC por escalón de la escalera (+ comparaciones laterales)
    steps = [("comp_fm", "comp_wols"), ("comp_wols", "comp_ridge"), ("comp_ridge", "comp_lgbm"),
             ("comp_ridge", "comp_rf"), ("comp_ridge", "comp_ebm"), ("comp_lgbm", "comp_ebm"),
             ("comp_ridge", "char46_ridge"), ("comp_lgbm", "char46_lgbm"), ("char46_wols", "char46_ridge"),
             ("char46_wols", "char46_lgbm"), ("char46_ridge", "char46_lgbm"), ("char46_ridge", "char46_ebm"),
             ("char46_lgbm", "char46_ebm")]
    rows = []
    for a, b in steps:
        if a in ics and b in ics:
            d = (ics[b] - ics[a]).dropna()
            m, t, _ = nw_tstat(d)
            rows.append({"de": names[a], "a": names[b], "ΔIC": m, "t_NW": t,
                         "meses_mejora": (d > 0).mean(), "sube_escalon(t>=2)": t >= 2})
    corr_fm = np.corrcoef(P.comp_fm.dropna(), P.comp_wols.dropna())[0, 1]
    D = pd.DataFrame(rows)
    # Regla del usuario: EBM solo se usa si LightGBM es CLARAMENTE mejor que la
    # regresión lineal (OLS agrupada) y que ridge (ΔIC con t NW >= 2 frente a ambos),
    # evaluada por separado en cada conjunto de variables.
    gates = {pref: gate_for(disc, P, pref) for pref in ["comp", "char46"] if f"{pref}_wols" in P}
    json.dump(gates, open(PROC / "ebm_gate.json", "w"), indent=1)
    print("Puerta EBM:", gates)
    for pref, g in gates.items():
        if not g["usar_EBM"]:
            # el intento se conserva en el registro (DSR/PBO), pero no se reporta ni pasa al holdout
            lab = names[f"{pref}_ebm"]
            T = T.drop(index=lab, errors="ignore")
            D = D[(D.de != lab) & (D.a != lab)]
            ics.pop(f"{pref}_ebm", None); lss.pop(f"{pref}_ebm", None)
    T.to_csv(TAB / "f4_escalera_y_carteras.csv", float_format="%.4f")
    D.to_csv(TAB / "f4_delta_ic_escalones.csv", index=False, float_format="%.4f")
    print(D.round(4).to_string()); print("corr(pred FM, pred OLS agrupada) =", round(corr_fm, 4))

    # Valor de cada cluster
    rows = []
    for mdl in ["ridge", "lgbm"]:
        full = ic_series(disc, pd.Series(P[f"loo_{mdl}_FULL"].values, index=disc.index))
        for k in cl["survivors"]:
            ick = ic_series(disc, pd.Series(P[f"loo_{mdl}_{k}"].values, index=disc.index))
            d = (full - ick).dropna()
            m, t, _ = nw_tstat(d)
            rows.append({"modelo": mdl, "cluster": k, "miembros": ", ".join(cl["clusters"][k]),
                         "ΔIC(con-sin)": m, "t_NW": t, "aporta(t>=2)": t >= 2})
    L = pd.DataFrame(rows)
    L.to_csv(TAB / "f4_valor_cluster_loo.csv", index=False, float_format="%.5f")
    print(L.pivot_table(index="cluster", columns="modelo", values=["ΔIC(con-sin)", "t_NW"]).round(4))

    # Figura: acumulados
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
    for col, ls in lss.items():
        axes[0].plot(ics[col].cumsum(), label=names[col], lw=1)
        axes[1].plot(np.log((1 + ls.net).cumprod()), label=names[col], lw=1)
    axes[0].set_title("IC acumulado OOS (1977–2003)"); axes[1].set_title("log riqueza long-short neta (10 pb)")
    axes[1].legend(fontsize=7); fig.tight_layout(); fig.savefig(FIG / "f4_acumulados.png", dpi=120)

    overfit()


def overfit(period=("1977-01-01", "2003-12-31"), tag="disc"):
    reg = pd.read_csv(TRIALS_CSV)
    R = pd.read_parquet(TRIALS_RET).loc[period[0]:period[1]]
    R = R[[c for c in R.columns if not c.startswith("H_")]].dropna(axis=1, thresh=int(0.9 * len(R)))
    R = R.dropna()
    sr_m = R.mean() / R.std()
    n_eff = effective_n_trials(R)
    rows = []
    for c in [c for c in R.columns if c.startswith("F4_")]:
        d = deflated_sharpe(R[c], sr_m.values, n_eff=int(round(n_eff)))
        d["trial"] = c
        rows.append(d)
    DS = pd.DataFrame(rows).set_index("trial").sort_values("SR_ann", ascending=False)
    pbo_all = pbo_cscv(R, S=16)
    pbo_models = pbo_cscv(R[[c for c in R.columns if c.startswith("F4_")]], S=16)
    DS.to_csv(TAB / f"f4_dsr_{tag}.csv", float_format="%.4f")
    json.dump({"N_intentos": int(R.shape[1]), "N_efectivo": n_eff, "T_meses": int(R.shape[0]),
               "PBO_todos_los_intentos": pbo_all, "PBO_solo_modelos_F4": pbo_models},
              open(TAB / f"f4_pbo_{tag}.json", "w"), indent=1)
    print(DS[["SR_ann", "PSR(0)", "DSR", "N", "T"]].round(3))
    print("N intentos", R.shape[1], "N efectivo %.1f" % n_eff, "PBO todos", round(pbo_all["PBO"], 3),
          "PBO modelos", round(pbo_models["PBO"], 3))


if __name__ == "__main__":
    stages = sys.argv[1:] or ["fm", "ladder", "chars", "chars_ebm", "loo", "shap", "eval"]
    cl, df, disc = load_data()
    for s in stages:
        print("#### etapa", s, flush=True)
        globals()[f"stage_{s}"](cl, disc)
