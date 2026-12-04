"""Fase 5: holdout 2004-2016 (una sola ejecución, todo congelado).

Congelado en el descubrimiento:
  * clusters, signos y supervivientes (clusters.json),
  * especificación de cada modelo y sus hiperparámetros (los modales del
    walk-forward de descubrimiento: frozen_params_*.json; FM, OLS, RF y EBM
    no tienen hiperparámetros elegidos),
  * cartera: deciles equiponderados, long-short, 10 pb por unidad de turnover.
  * modelo PRINCIPAL elegido con la regla de la escalera (se sube de escalón
    solo si ΔIC tiene t NW >= 2), decidida antes de abrir el holdout.
El procedimiento de estimación (walk-forward anual, ventana de 10 años, purga
de 1 mes) se aplica igual que en el descubrimiento; no se reajusta nada.
"""
import json

import numpy as np
import pandas as pd

from common import (CHARS, PROC, TAB, TRIALS_RET, deflated_sharpe, effective_n_trials,
                    log_trial, nw_tstat, sharpe)
from wf import decile_ls, ic_series, spanning, summarize, walk_forward

import importlib
m4 = importlib.import_module("04_models")

FIRST, LAST = 2004, 2016


def primary_model() -> str:
    D = pd.read_csv(TAB / "f4_delta_ic_escalones.csv")
    ladder = ["1 FM-Lewellen (compuestos)", "2 OLS agrupada (compuestos)", "3 Ridge (compuestos)",
              "4 LightGBM (compuestos)"]
    cur = ladder[0]
    for nxt in ladder[1:]:
        r = D[(D.de == cur) & (D.a == nxt)]
        if len(r) and r.t_NW.iloc[0] >= 2:
            cur = nxt
        elif nxt == ladder[1]:
            cur = nxt  # FM -> OLS agrupada: deben coincidir (comprobación, no escalón)
        else:
            break
    return cur


def main():
    cl, df, _ = m4.load_data()
    df = df[df.rdate <= "2016-12-31"].reset_index(drop=True)
    hold_mask = (df.rdate >= "2004-01-01").values
    fc = json.load(open(PROC / "frozen_params_comp.json"))
    f46 = json.load(open(PROC / "frozen_params_char46.json"))
    feats = cl["survivors"]
    primary = primary_model()
    print("Modelo principal (regla de la escalera):", primary)

    specs = {"comp_fm": ("1 FM-Lewellen (compuestos)", feats, "fm", None),
             "comp_wols": ("2 OLS agrupada (compuestos)", feats, "wols", None),
             "comp_ridge": ("3 Ridge (compuestos)", feats, "ridge", fc["ridge_alpha"]),
             "comp_lgbm": ("4 LightGBM (compuestos)", feats, "lgbm", fc["lgbm"]),
             "comp_rf": ("Random forest (compuestos)", feats, "rf", None),
             "comp_ebm": ("EBM (compuestos)", feats, "ebm", None),
             "char46_wols": ("OLS agrupada (46 características)", CHARS, "wols", None),
             "char46_ridge": ("Ridge (46 características)", CHARS, "ridge", f46["ridge_alpha"]),
             "char46_lgbm": ("LightGBM (46 características)", CHARS, "lgbm", f46["lgbm"]),
             "char46_ebm": ("EBM (46 características)", CHARS, "ebm", None)}
    gates = json.load(open(PROC / "ebm_gate.json"))
    for pref in ["comp", "char46"]:
        if not gates.get(pref, {}).get("usar_EBM", False):
            specs.pop(f"{pref}_ebm", None)  # LightGBM no supera claramente a los lineales
    H = df[hold_mask].reset_index(drop=True)
    big = H.LME > 0
    rows, preds = [], {}
    for key, (lab, fs, mdl, fp) in specs.items():
        p, _ = walk_forward(df, fs, mdl, FIRST, LAST, fixed_params=fp, verbose=False)
        p = pd.Series(p[hold_mask].values, index=H.index)
        preds[key] = p
        ic = ic_series(H, p)
        ls = decile_ls(H, p)
        lsb = decile_ls(H, p, mask=big)
        r = summarize(lab, ic, ls)
        r["Sharpe_neto_mitad_grande"] = sharpe(lsb.net)
        sp = spanning(ls.net)
        r.update({"alfa_FF5+UMD_%mes(neto)": sp["alpha_%mes"], "t_alfa": sp["t_alpha"], "R2_spanning": sp["R2"]})
        sp2 = spanning(lsb.net)
        r.update({"alfa_mitad_grande": sp2["alpha_%mes"], "t_alfa_mitad_grande": sp2["t_alpha"]})
        r["PRINCIPAL"] = lab == primary
        rows.append(r)
        log_trial(f"H_{key}", "F5_holdout", ls.net, {"modelo": lab})
        pd.DataFrame({"ic": ic}).join(ls).to_parquet(PROC / f"hold_{key}.parquet")
        print(lab, "IC=%.4f t=%.2f SRnet=%.2f" % (r["IC_medio"], r["t_NW_IC"], r["Sharpe_neto"]), flush=True)
    pd.DataFrame(preds).to_parquet(PROC / "preds_hold.parquet")
    T = pd.DataFrame(rows).set_index("modelo")

    # Encogimiento frente al descubrimiento y DSR recalculado
    D = pd.read_csv(TAB / "f4_escalera_y_carteras.csv", index_col=0)
    T["IC_descubrimiento"] = D.reindex(T.index)["IC_medio"]
    T["Sharpe_neto_descubrimiento"] = D.reindex(T.index)["Sharpe_neto"]
    T["encogimiento_IC_%"] = 100 * (1 - T.IC_medio / T.IC_descubrimiento)
    T["encogimiento_Sharpe_%"] = 100 * (1 - T.Sharpe_neto / T.Sharpe_neto_descubrimiento)
    T["mismo_signo"] = np.sign(T.IC_medio) == np.sign(T.IC_descubrimiento)
    R = pd.read_parquet(TRIALS_RET)
    Rd = R.loc["1977-01-01":"2003-12-31", [c for c in R.columns if not c.startswith("H_")]]
    Rd = Rd.dropna(axis=1, thresh=int(0.9 * len(Rd))).dropna()
    sr_m = (Rd.mean() / Rd.std()).values
    n_eff = int(round(effective_n_trials(Rd)))
    dsr = {}
    for key, (lab, *_r) in specs.items():
        d = deflated_sharpe(R[f"H_{key}"].loc["2004":"2016"], sr_m, n_eff=n_eff + len(specs))
        dsr[lab] = d["DSR"]
        T.loc[lab, "PSR(0)_holdout"] = d["PSR(0)"]
    T["DSR_holdout"] = pd.Series(dsr)
    T.to_csv(TAB / "f5_holdout.csv", float_format="%.4f")
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(T.round(3))

    # Comprobación SHAP en el holdout: ¿mantiene signo el catálogo robusto?
    import shap
    S46 = pd.read_csv(TAB / "f4_shap_estabilidad_char46.csv", index_col=0)
    rob = list(S46.index[S46.ROBUSTO])
    _, _, fitted = walk_forward(df, CHARS, "lgbm", FIRST, LAST, fixed_params=f46["lgbm"],
                                keep_models=True, verbose=False)
    rng = np.random.default_rng(0)
    years = df.rdate.dt.year.values
    recs = []
    for Y, m in fitted.items():
        idx = rng.choice(np.flatnonzero(years == Y), 4000, replace=False)
        X = df.loc[idx, CHARS].values.astype(np.float32)
        sv = shap.TreeExplainer(m.m.booster_).shap_values(X)
        for j, f in enumerate(CHARS):
            recs.append(pd.DataFrame({"year": Y, "feature": f, "x": X[:, j], "shap": sv[:, j]}))
    S = pd.concat(recs)
    S.to_parquet(PROC / "shap_char46_holdout.parquet")
    chk = []
    for f in CHARS:
        g = S[S.feature == f]
        dec = pd.qcut(g.x.rank(method="first"), 10, labels=False)
        prof = g.groupby(dec).shap.mean()
        rho = pd.Series(prof.values).corr(pd.Series(range(10)), method="spearman")
        chk.append({"feature": f, "robusto_descubrimiento": f in rob,
                    "signo_descubrimiento": S46.loc[f, "signo_global"], "rho_bins_holdout": rho,
                    "mean_abs_shap_holdout": g.shap.abs().mean(),
                    "mantiene_signo": np.sign(rho) == S46.loc[f, "signo_global"]})
    C = pd.DataFrame(chk).set_index("feature").sort_values("mean_abs_shap_holdout", ascending=False)
    C.to_csv(TAB / "f5_shap_holdout_check.csv", float_format="%.4f")
    print(C[C.robusto_descubrimiento].round(3))


def recompute_bookkeeping():
    """Re-registra las series del holdout YA calculadas y recalcula el DSR.

    No vuelve a estimar ningún modelo (el holdout se ejecuta una sola vez): lee
    las series guardadas en hold_*.parquet. Corrige un fallo de log_trial que
    descartaba las fechas posteriores a 2003 al registrar los intentos H_.
    """
    T = pd.read_csv(TAB / "f5_holdout.csv", index_col=0)
    keys = {"1 FM-Lewellen (compuestos)": "comp_fm", "2 OLS agrupada (compuestos)": "comp_wols",
            "3 Ridge (compuestos)": "comp_ridge", "4 LightGBM (compuestos)": "comp_lgbm",
            "Random forest (compuestos)": "comp_rf", "OLS agrupada (46 características)": "char46_wols",
            "Ridge (46 características)": "char46_ridge", "LightGBM (46 características)": "char46_lgbm",
            "EBM (46 características)": "char46_ebm"}
    keys = {k: v for k, v in keys.items() if k in T.index}
    for lab, key in keys.items():
        log_trial(f"H_{key}", "F5_holdout", pd.read_parquet(PROC / f"hold_{key}.parquet")["net"], {"modelo": lab})
    R = pd.read_parquet(TRIALS_RET)
    Rd = R.loc["1977-01-01":"2003-12-31", [c for c in R.columns if not c.startswith("H_")]]
    Rd = Rd.dropna(axis=1, thresh=int(0.9 * len(Rd))).dropna()
    sr_m = (Rd.mean() / Rd.std()).values
    n_eff = int(round(effective_n_trials(Rd))) + len(keys)
    for lab, key in keys.items():
        d = deflated_sharpe(R[f"H_{key}"].loc["2004":"2016"], sr_m, n_eff=n_eff)
        T.loc[lab, "PSR(0)_holdout"] = d["PSR(0)"]
        T.loc[lab, "DSR_holdout"] = d["DSR"]
        T.loc[lab, "SR0_anual_holdout"] = d["SR0_m"] * np.sqrt(12)
        T.loc[lab, "N_eff_DSR"] = n_eff
    # Variante (b): el holdout es una prueba nueva; la multiplicidad relevante son
    # los modelos evaluados en él (N = nº de modelos, varianza de sus Sharpe en el holdout)
    Rh = R.loc["2004":"2016", [f"H_{k}" for k in keys.values()]]
    srh = (Rh.mean() / Rh.std()).values
    for lab, key in keys.items():
        d = deflated_sharpe(Rh[f"H_{key}"], srh, n_eff=len(keys))
        T.loc[lab, "SR0_anual_holdout_soloH"] = d["SR0_m"] * np.sqrt(12)
        T.loc[lab, "DSR_holdout_soloH"] = d["DSR"]
    T.to_csv(TAB / "f5_holdout.csv", float_format="%.4f")
    with pd.option_context("display.width", 200):
        print(T[["Sharpe_neto", "PSR(0)_holdout", "SR0_anual_holdout", "DSR_holdout",
                 "SR0_anual_holdout_soloH", "DSR_holdout_soloH"]].round(3))


if __name__ == "__main__":
    import sys
    if "--bookkeeping" in sys.argv:
        recompute_bookkeeping()
    else:
        main()
