"""Modelos por sector con hiperparámetros adaptados (análisis posterior al holdout).

Tres variantes frente al modelo común y al modelo por sector con los
hiperparámetros del común (11_sector_training.py). Mismo walk-forward anual
(ventana de 10 años, purga de 1 mes); toda elección se hace en la validación
interna (2 últimos años de la ventana, con purga) de los años de DESCUBRIMIENTO
(<= 2003) y se congela (valor modal) para el holdout 2004-2016 y el piloto.

A. Rejilla compartida de un factor de escala c (un único valor por año para
   todos los sectores, elegido con el IC dentro del sector agregado):
     ridge:    alpha_s = c * (n_s / n) * alpha_común
     LightGBM: min_child_samples_s = c * (n_s / n) * mcs_común, con las dos
               configuraciones de num_leaves del modelo común; número de árboles
               por early stopping en la validación interna de cada sector.
B. Rejilla completa por sector (mismo protocolo que el modelo común, con
   valores adecuados a muestras pequeñas):
     ridge:    alpha en {1e-2, ..., 1e5}
     LightGBM: num_leaves {7, 31} x min_child_samples {50, 200, 1000}.
C. Encogimiento hacia el modelo común por Bayes empírico (sin rejilla), para la
   OLS de compuestos (principal) y el ridge-46:
     beta_s = argmin sum W (y - X b)^2 + lambda_s ||b - beta_común||^2
     lambda_s = sigma_s^2 / tau^2, con tau^2 (dispersión real de los
     coeficientes entre sectores) estimada por momentos cada año:
     media de (beta_s_OLS - beta_común)^2 menos la varianza de muestreo.
     Nota: la varianza de muestreo supone errores independientes; la correlación
     dentro del mes la infravalora, lo que tiende a separar algo más los sectores.
Evaluación: IC dentro del sector y cartera neutral por sector (deciles, 10 pb).
"""
import importlib
import json
import time
from collections import Counter

import lightgbm as lgb
import numpy as np
import pandas as pd

from common import BASE_PROC, CHARS, PROC, SEED, TAB, UNIVERSE, log_trial, nw_tstat, sharpe
from wf import INNER_VAL_YEARS, TRAIN_YEARS, LGBM, decile_ls, ridge_fit, spanning

m4 = importlib.import_module("04_models")
s9 = importlib.import_module("09_sectors")
s11 = importlib.import_module("11_sector_training")

C_GRID = [0.1, 0.3, 1.0, 3.0, 10.0]
RIDGE_GRID_B = [1e-2, 1e-1, 1.0, 1e1, 1e2, 1e3, 1e4, 1e5]
LGBM_GRID_B = [dict(num_leaves=nl, min_child_samples=m) for nl in (7, 31) for m in (50, 200, 1000)]
LGBM_POOL_CFGS = LGBM.GRID  # [(7, 2000), (31, 1000)]
BASE = {**LGBM.BASE}
MIN_TRAIN, MIN_FIT, MIN_MCS = 2000, 1000, 20
LAST_DISC = 2003
import os
SKIP_LGBM = os.environ.get("SKIP_LGBM") == "1"  # universo completo: LightGBM inviable en tiempo


# ---------------------------------------------------------------------------
# utilidades
# ---------------------------------------------------------------------------
def score(rd, sec, pred, y) -> float:
    s = s11.within_ic(rd, sec, pred, y)
    return float(s.mean()) if len(s) else -np.inf


def ridge_pred(X, y, w, a, Xt):
    b = ridge_fit(X, y, w, a)
    return b[0] + Xt @ b[1:]


def lgbm_es(X, y, w, Xv, yv, params):
    m = lgb.LGBMRegressor(**{**BASE, **params})
    m.fit(X, y, sample_weight=w / w.mean(), eval_set=[(Xv, yv)],
          callbacks=[lgb.early_stopping(100, verbose=False)])
    it = max(m.best_iteration_ or 50, 50)
    return m.predict(Xv, num_iteration=it), int(it * (1 + INNER_VAL_YEARS / TRAIN_YEARS))


def lgbm_fit_pred(X, y, w, params, n_est, Xt):
    m = lgb.LGBMRegressor(**{**BASE, **params, "n_estimators": int(n_est)})
    m.fit(X, y, sample_weight=w / w.mean())
    return m.predict(Xt)


def eb_shrink(X, y, w, sec, sectors, center_alpha, Xt, sec_t):
    """Bayes empírico: encoge cada sector hacia el modelo común del mismo periodo."""
    W = w / w.mean()
    b0 = ridge_fit(X, y, w, center_alpha)
    k = X.shape[1]
    stats, d2, vs = {}, [], []
    for s in sectors:
        m = sec == s
        Xs = np.column_stack([np.ones(m.sum()), X[m]])
        Ws = W[m]
        A = Xs.T @ (Xs * Ws[:, None])
        c = Xs.T @ (Ws * y[m])
        try:
            bs = np.linalg.solve(A, c)
            Ainv = np.linalg.inv(A)
        except np.linalg.LinAlgError:
            continue
        e = y[m] - Xs @ bs
        sig2 = float((Ws * e ** 2).sum() / max(m.sum() - k - 1, 1))
        V = sig2 * np.diag(Ainv)[1:]
        d2.append(((bs[1:] - b0[1:]) ** 2).mean())
        vs.append(V.mean())
        stats[s] = (A, c, sig2)
    tau2 = max(0.0, float(np.mean(d2) - np.mean(vs))) if d2 else 0.0
    pred = np.full(len(Xt), np.nan)
    lam = {}
    L = np.eye(k + 1)
    L[0, 0] = 0.0
    for s, (A, c, sig2) in stats.items():
        mt = sec_t == s
        if not mt.any():
            continue
        if tau2 <= 0:
            b = b0
            lam[s] = np.inf
        else:
            lam[s] = sig2 / tau2
            b = np.linalg.solve(A + lam[s] * L, c + lam[s] * L @ b0)
        pred[mt] = b[0] + Xt[mt] @ b[1:]
    return pred, tau2, lam


def modal(xs):
    return Counter(xs).most_common(1)[0][0] if xs else None


# ---------------------------------------------------------------------------
def main():
    t0 = time.time()
    cl, df, _ = m4.load_data()
    df = df[df.rdate <= "2016-12-31"].reset_index(drop=True)
    feats = cl["survivors"]
    f46 = json.load(open(PROC / "frozen_params_char46.json"))
    a_pool = f46["ridge_alpha"]
    S = pd.read_parquet(BASE_PROC / "sectors.parquet")[["date", "permno", "sector12"]].dropna()
    df["sector"] = df[["rdate", "permno"]].merge(S.rename(columns={"date": "rdate"}),
                                                 on=["rdate", "permno"], how="left").sector12.values
    df = df[df.sector.notna()].reset_index(drop=True)
    X46 = df[CHARS].values.astype(np.float64)
    Xc = df[feats].values.astype(np.float64)
    y, w = df.y_rank.values, df.w_t.values
    rd, yrs, sec = df.rdate.values, df.rdate.dt.year.values, df.sector.values

    P = {k: np.full(len(df), np.nan) for k in
         ["A_ridge", "B_ridge", "C_ridge", "C_wols", "A_lgbm", "B_lgbm"]}
    log = {"A_ridge": {}, "B_ridge": {}, "A_lgbm": {}, "B_lgbm": {}, "C": {}}

    for Y in range(1977, 2017):
        ty = time.time()
        disc = Y <= LAST_DISC
        tr = (yrs >= Y - TRAIN_YEARS) & (yrs <= Y - 1)
        tr &= rd != rd[tr].max()
        te = yrs == Y
        cut = np.datetime64(f"{Y - INNER_VAL_YEARS}-01-01")
        fi = tr & (rd < cut)
        fi &= rd != rd[fi].max()
        va = tr & (rd >= cut)
        cnt = pd.Series(sec[tr]).value_counts()
        sectors = [s for s in cnt.index if cnt[s] >= MIN_TRAIN and (fi & (sec == s)).sum() >= MIN_FIT]
        n_tot = tr.sum()
        r = {s: cnt[s] / n_tot for s in sectors}
        msk = {s: (sec == s) for s in sectors}

        # ---------------- A: ridge con factor de escala compartido ----------------
        if disc:
            best = None
            for c in C_GRID:
                pv = np.full(len(df), np.nan)
                for s in sectors:
                    f, v = fi & msk[s], va & msk[s]
                    pv[v] = ridge_pred(X46[f], y[f], w[f], c * r[s] * a_pool, X46[v])
                sc = score(rd[va], sec[va], pv[va], y[va])
                if best is None or sc > best[0]:
                    best = (sc, c)
            cA = best[1]
            log["A_ridge"][Y] = cA
        else:
            cA = modal(list(log["A_ridge"].values()))
        for s in sectors:
            t_, e_ = tr & msk[s], te & msk[s]
            if e_.any():
                P["A_ridge"][e_] = ridge_pred(X46[t_], y[t_], w[t_], cA * r[s] * a_pool, X46[e_])

        # ---------------- B: ridge con rejilla por sector ----------------
        for s in sectors:
            if disc:
                f, v = fi & msk[s], va & msk[s]
                scs = {a: score(rd[v], sec[v], ridge_pred(X46[f], y[f], w[f], a, X46[v]), y[v])
                       for a in RIDGE_GRID_B}
                a_s = max(scs, key=scs.get)
                log["B_ridge"].setdefault(s, {})[Y] = a_s
            else:
                hist = list(log["B_ridge"].get(s, {}).values())
                a_s = modal(hist) if hist else modal([v for d in log["B_ridge"].values() for v in d.values()])
            t_, e_ = tr & msk[s], te & msk[s]
            if e_.any():
                P["B_ridge"][e_] = ridge_pred(X46[t_], y[t_], w[t_], a_s, X46[e_])

        # ---------------- C: Bayes empírico (cada año, sin elección) ----------------
        for key, X, ca in (("C_wols", Xc, 0.0), ("C_ridge", X46, a_pool)):
            pred, tau2, lam = eb_shrink(X[tr], y[tr], w[tr], sec[tr], sectors, ca, X[te], sec[te])
            P[key][te] = pred
            log["C"].setdefault(key, {})[Y] = {"tau2": tau2, "lambda": lam,
                                               "n": {s: int(cnt[s]) for s in sectors}}

        # ---------------- A: LightGBM con factor de escala compartido ----------------
        cL = nl = None
        if SKIP_LGBM:
            print(f"{UNIVERSE} {Y}: {len(sectors)} sectores, cA={cA} ({time.time() - ty:.0f}s)", flush=True)
            continue
        if disc:
            best = None
            for c in C_GRID:
                for g in LGBM_POOL_CFGS:
                    pv = np.full(len(df), np.nan)
                    nest = {}
                    for s in sectors:
                        f, v = fi & msk[s], va & msk[s]
                        prm = {"num_leaves": g["num_leaves"],
                               "min_child_samples": max(MIN_MCS, int(round(c * r[s] * g["min_child_samples"])))}
                        pv[v], nest[s] = lgbm_es(X46[f], y[f], w[f], X46[v], y[v], prm)
                    sc = score(rd[va], sec[va], pv[va], y[va])
                    if best is None or sc > best[0]:
                        best = (sc, c, g["num_leaves"], g["min_child_samples"], nest)
            _, cL, nl, mc, nest = best
            log["A_lgbm"][Y] = {"c": cL, "num_leaves": nl, "mcs_común": mc, "n_est": nest}
        else:
            ch = [(d["c"], d["num_leaves"], d["mcs_común"]) for d in log["A_lgbm"].values() if isinstance(d, dict) and "c" in d]
            cL, nl, mc = modal(ch)
            nest = {}
            for s in sectors:
                h = [d["n_est"][s] for d in log["A_lgbm"].values()
                     if isinstance(d, dict) and (d.get("c"), d.get("num_leaves"), d.get("mcs_común")) == (cL, nl, mc)
                     and s in d.get("n_est", {})]
                nest[s] = int(np.median(h)) if h else 100
        for s in sectors:
            t_, e_ = tr & msk[s], te & msk[s]
            if e_.any():
                prm = {"num_leaves": nl, "min_child_samples": max(MIN_MCS, int(round(cL * r[s] * mc)))}
                P["A_lgbm"][e_] = lgbm_fit_pred(X46[t_], y[t_], w[t_], prm, nest.get(s, 100), X46[e_])

        # ---------------- B: LightGBM con rejilla por sector ----------------
        for s in sectors:
            if disc:
                f, v = fi & msk[s], va & msk[s]
                best = None
                for g in LGBM_GRID_B:
                    pv, ne = lgbm_es(X46[f], y[f], w[f], X46[v], y[v], g)
                    sc = score(rd[v], sec[v], pv, y[v])
                    if best is None or sc > best[0]:
                        best = (sc, g, ne)
                _, g_s, ne_s = best
                log["B_lgbm"].setdefault(s, {})[Y] = {**g_s, "n_est": ne_s}
            else:
                hist = list(log["B_lgbm"].get(s, {}).values())
                if not hist:
                    hist = [v for d in log["B_lgbm"].values() for v in d.values()]
                g_s = dict(zip(("num_leaves", "min_child_samples"),
                               modal([(h["num_leaves"], h["min_child_samples"]) for h in hist])))
                ne_s = int(np.median([h["n_est"] for h in hist if
                                      (h["num_leaves"], h["min_child_samples"]) == tuple(g_s.values())]))
            t_, e_ = tr & msk[s], te & msk[s]
            if e_.any():
                P["B_lgbm"][e_] = lgbm_fit_pred(X46[t_], y[t_], w[t_], g_s, ne_s, X46[e_])
        print(f"{UNIVERSE} {Y}: {len(sectors)} sectores, cA={cA}, LGBM-A c={cL} nl={nl} "
              f"({time.time() - ty:.0f}s, total {(time.time() - t0) / 60:.0f} min)", flush=True)

    # ------------------------------------------------------------------ guardar
    out = df[["rdate", "permno", "sector", "ret"]].copy()
    for k, v in P.items():
        out[k] = v
    prev = pd.read_parquet(PROC / "preds_por_sector.parquet")
    key = ["rdate", "permno"]
    out = out.merge(prev[key + ["pool_comp_wols", "pool_char46_ridge", "pool_char46_lgbm",
                                "sect_comp_wols", "sect_char46_ridge", "sect_char46_lgbm"]], on=key, how="left")
    out.to_parquet(PROC / "preds_sector_tuning.parquet", index=False)
    if SKIP_LGBM:
        P_ok = {k: v for k, v in P.items() if "lgbm" not in k}
        json.dump(log, open(PROC / "sector_tuning_log.json", "w"), indent=0, default=str)
        evaluate(out.drop(columns=["A_lgbm", "B_lgbm"]))
        return
    frozen = {"A_ridge_c": modal(list(log["A_ridge"].values())),
              "A_lgbm": {k: v for k, v in zip(("c", "num_leaves", "mcs_común"),
                                               modal([(d["c"], d["num_leaves"], d["mcs_común"])
                                                      for Y, d in log["A_lgbm"].items() if Y <= LAST_DISC]))},
              "B_ridge": {s: modal([a for Y, a in d.items() if Y <= LAST_DISC]) for s, d in log["B_ridge"].items()},
              "B_lgbm": {s: {**dict(zip(("num_leaves", "min_child_samples"),
                                        modal([(h["num_leaves"], h["min_child_samples"])
                                               for Y, h in d.items() if Y <= LAST_DISC]))),
                             "n_est": int(np.median([h["n_est"] for Y, h in d.items() if Y <= LAST_DISC]))}
                         for s, d in log["B_lgbm"].items() if any(Y <= LAST_DISC for Y in d)}}
    fA = frozen["A_lgbm"]
    frozen["A_lgbm"]["n_est"] = {}
    for s in set(s for d in log["A_lgbm"].values() for s in d.get("n_est", {})):
        h = [d["n_est"][s] for Y, d in log["A_lgbm"].items() if Y <= LAST_DISC and s in d["n_est"]
             and (d["c"], d["num_leaves"], d["mcs_común"]) == (fA["c"], fA["num_leaves"], fA["mcs_común"])]
        if h:
            frozen["A_lgbm"]["n_est"][s] = int(np.median(h))
    frozen["a_pool"] = a_pool
    json.dump(frozen, open(PROC / "sector_tuning_frozen.json", "w"), indent=1, default=str)
    json.dump(log, open(PROC / "sector_tuning_log.json", "w"), indent=0, default=str)
    evaluate(out)


VERSIONS = {
    "OLS agrupada (compuestos), PRINCIPAL": [("común", "pool_comp_wols"), ("por sector, hiperp. comunes", "sect_comp_wols"),
                                             ("C: Bayes empírico", "C_wols")],
    "Ridge (46)": [("común", "pool_char46_ridge"), ("por sector, hiperp. comunes", "sect_char46_ridge"),
                   ("A: escala compartida", "A_ridge"), ("B: rejilla por sector", "B_ridge"),
                   ("C: Bayes empírico", "C_ridge")],
    "LightGBM (46)": [("común", "pool_char46_lgbm"), ("por sector, hiperp. comunes", "sect_char46_lgbm"),
                      ("A: escala compartida", "A_lgbm"), ("B: rejilla por sector", "B_lgbm")],
}


def evaluate(out, periods=None, tag=""):
    periods = periods or {"desc 1977-2003": ("1977-01-01", "2003-12-31"),
                          "holdout 2004-2016": ("2004-01-01", "2016-12-31")}
    rows = []
    for per, (a, b) in periods.items():
        o = out[(out.rdate >= a) & (out.rdate <= b)]
        for mod, vers in VERSIONS.items():
            vers = [(l, c) for l, c in vers if c in o]
            cols = [c for _, c in vers]
            oo = o[o[cols].notna().all(axis=1)].reset_index(drop=True)
            base = s11.within_ic(oo.rdate, oo.sector, oo[vers[0][1]], oo.ret)
            for lab, col in vers:
                if col not in oo:
                    continue
                ic = s11.within_ic(oo.rdate, oo.sector, oo[col], oo.ret)
                ls = decile_ls(oo, s9.neutral_pred(oo, oo[col], oo.sector))
                sp = spanning(ls.net)
                d = (ic - base).dropna()
                rows.append({"universo": UNIVERSE + tag, "periodo": per, "modelo": mod, "versión": lab,
                             "IC": ic.mean(), "t_IC": nw_tstat(ic)[1],
                             "dIC_vs_común": d.mean() if lab != "común" else np.nan,
                             "t_dIC": nw_tstat(d)[1] if lab != "común" else np.nan,
                             "Sharpe_neto": sharpe(ls.net), "alfa_%mes": sp["alpha_%mes"],
                             "t_alfa": sp["t_alpha"], "filas": len(oo)})
                if lab[:2] in ("A:", "B:", "C:") and not tag:
                    log_trial(f"sector_{col}_{per[:4]}", "post-holdout: modelos por sector", ls.net,
                              {"modelo": mod, "versión": lab, "periodo": per})
    R = pd.DataFrame(rows)
    if not tag:
        R.to_csv(TAB / "f12_sector_hiperparametros.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_rows", 200):
        print(R.drop(columns=["universo", "filas"]).round(3).to_string(index=False))
    return R


if __name__ == "__main__":
    main()
