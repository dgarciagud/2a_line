"""Experimento Darwinex: universo operable de las 600 mayores, costes CFD y LambdaRank.

Diseño fijado antes de ver resultados en data/processed/darwinex/preregistro.json.

Etapas (variable STAGE):
  disc  -> walk-forward 1977-2003, selección de hiperparámetros por año (validación
           interna, IC sobre las 600 mayores). Guarda un fichero por año (reanudable).
  hold  -> 2004-2016 con los valores modales del descubrimiento congelados.
  eval  -> IC, carteras (deciles y bandas) y costes por escenario; tablas f13_*.

Uso:  STAGE=disc python 13_darwinex.py   (YEARS=1977-1990 para un tramo)
"""
from __future__ import annotations

import json
import os
import time
from collections import Counter

import numpy as np
import pandas as pd

from common import CHARS, PROC, SEED, TAB as TABLES, load_panel, sharpe
from wf import INNER_VAL_YEARS, TRAIN_YEARS, ridge_fit, spanning

OUT = PROC / "darwinex"
OUT.mkdir(exist_ok=True)
TOP_N = 600
GRID = [dict(num_leaves=7, min_child_samples=2000), dict(num_leaves=31, min_child_samples=1000)]
BASE = dict(learning_rate=0.03, subsample=0.7, subsample_freq=1, colsample_bytree=0.7,
            reg_lambda=1.0, verbose=-1, n_jobs=4, random_state=SEED)
N_MAX, STEP = 1500, 100
LR_LAMBDA, N_MAX_LAMBDA, STEP_LAMBDA = 0.1, 500, 50
LAMBDA_CFG = dict(num_leaves=31, min_child_samples=1000)
MODELS = ["ols46", "lgbm_reg", "lgbm_xendcg", "lgbm_lambdarank"]


# ---------------------------------------------------------------------------
# Datos
# ---------------------------------------------------------------------------
def load():
    df = load_panel(cols=["permno", "ret", "y_rank", "w_t", "LME"] + CHARS)
    df = df[df.rdate <= "2016-12-31"].sort_values(["rdate", "permno"]).reset_index(drop=True)
    df["top"] = df.groupby("rdate").LME.rank(ascending=False, method="first") <= TOP_N
    # deciles del retorno dentro del mes (etiquetas de ranking, todo el universo)
    df["lab"] = df.groupby("rdate").ret.transform(
        lambda s: np.floor((s.rank(method="first") - 1) / len(s) * 10)).astype(int)
    return df


def rerank_top(df: pd.DataFrame) -> np.ndarray:
    """Características re-rankeadas dentro de las 600 mayores, en [-0.5, 0.5]."""
    T = df.loc[df.top, ["rdate"] + CHARS]
    R = T.groupby("rdate")[CHARS].rank(method="average")
    n = T.groupby("rdate")[CHARS[0]].transform("size")
    return ((R.sub(1)).div(n - 1, axis=0) - 0.5).values.astype(np.float32)


def spearman_ic(dates, pred, ret) -> float:
    d = pd.DataFrame({"d": dates, "p": pred, "r": ret})
    return d.groupby("d")[["p", "r"]].apply(
        lambda g: g.p.rank().corr(g.r.rank())).mean()


# ---------------------------------------------------------------------------
# Modelos
# ---------------------------------------------------------------------------
def groups(dates):
    _, c = np.unique(dates, return_counts=True)  # filas ordenadas por fecha
    return c


def fit_lgbm(kind, X, y, lab, dates, cfg, n_est, lr=0.03, direction=+1):
    import lightgbm as lgb
    p = {**BASE, **cfg, "n_estimators": n_est, "learning_rate": lr}
    if kind == "reg":
        return lgb.LGBMRegressor(**p).fit(X, y)
    labels = lab if direction > 0 else 9 - lab
    if kind == "xendcg":
        return lgb.LGBMRanker(objective="rank_xendcg", **p).fit(X, labels, group=groups(dates))
    return lgb.LGBMRanker(objective="lambdarank", lambdarank_truncation_level=100,
                          label_gain=list(range(10)), **p).fit(X, labels, group=groups(dates))


def score(models, X, dates, it=None):
    """Regresión: predicción. Ranking simétrico: rango(subida) - rango(bajada) en el mes."""
    if len(models) == 1:
        return models[0].predict(X, num_iteration=it)
    up = pd.Series(models[0].predict(X, num_iteration=it)).groupby(dates).rank(pct=True)
    dn = pd.Series(models[1].predict(X, num_iteration=it)).groupby(dates).rank(pct=True)
    return (up - dn).values


def kind_of(m):
    return {"lgbm_reg": "reg", "lgbm_xendcg": "xendcg", "lgbm_lambdarank": "lambdarank"}[m]


def select_lgbm(kind, Xf, yf, lf, df_, Xv, dv, rv, mv):
    """Elige (configuración, nº de árboles) por IC sobre las 600 mayores de la validación."""
    if kind == "lambdarank":
        cfgs, nmax, step, lr = [LAMBDA_CFG], N_MAX_LAMBDA, STEP_LAMBDA, LR_LAMBDA
    else:
        cfgs, nmax, step, lr = GRID, N_MAX, STEP, 0.03
    dirs = [+1] if kind == "reg" else [+1, -1]
    best, log = None, []
    for cfg in cfgs:
        ms = [fit_lgbm(kind, Xf, yf, lf, df_, cfg, nmax, lr, d) for d in dirs]
        for it in range(step, nmax + 1, step):
            ic = spearman_ic(dv[mv], score(ms, Xv[mv], dv[mv], it), rv[mv])
            log.append({**cfg, "it": it, "ic": round(float(ic), 5)})
            if best is None or ic > best[0]:
                best = (ic, cfg, it)
    _, cfg, it = best
    return {**cfg, "n_estimators": int(it * (1 + INNER_VAL_YEARS / TRAIN_YEARS)), "lr": lr}, log


def run_year(df, X, X6, Y, frozen=None):
    t0 = time.time()
    years = df.rdate.dt.year.values
    rd = df.rdate.values
    y, lab, w, top = df.y_rank.values, df.lab.values, df.w_t.values, df.top.values
    tr = (years >= Y - TRAIN_YEARS) & (years <= Y - 1)
    tr &= rd != rd[tr].max()
    te = (years == Y) & top
    te_idx = np.where(te)[0]
    # posición de las filas de test dentro de X6 (que solo tiene filas top)
    pos6 = np.cumsum(top) - 1
    out = df.loc[te, ["rdate", "permno", "LME", "ret"]].reset_index(drop=True)
    info = {"Y": Y}

    # OLS 46
    b = ridge_fit(X[tr], y[tr], w[tr], 0.0)
    out["ols46_u"] = b[0] + X[te] @ b[1:]
    out["ols46_6"] = b[0] + X6[pos6[te_idx]] @ b[1:]

    if frozen is None:
        cut = np.datetime64(f"{Y - INNER_VAL_YEARS}-01-01")
        fi = tr & (rd < cut)
        fi &= rd != rd[fi].max()
        vi = tr & (rd >= cut)
        mv = top[vi]
    for m in MODELS[1:]:
        kind = kind_of(m)
        if frozen is None:
            sel, log = select_lgbm(kind, X[fi], y[fi], lab[fi], rd[fi], X[vi], rd[vi],
                                   df.ret.values[vi], mv)
            info[m] = {"sel": sel, "log": log}
        else:
            sel = frozen[m]
            info[m] = {"sel": sel}
        cfg = {k: sel[k] for k in ("num_leaves", "min_child_samples")}
        dirs = [+1] if kind == "reg" else [+1, -1]
        ms = [fit_lgbm(kind, X[tr], y[tr], lab[tr], rd[tr], cfg, sel["n_estimators"], sel["lr"], d)
              for d in dirs]
        out[f"{m}_u"] = score(ms, X[te], rd[te])
        out[f"{m}_6"] = score(ms, X6[pos6[te_idx]], rd[te])
        print(f"   {Y} {m}: {sel} ({time.time()-t0:.0f}s)", flush=True)
    info["secs"] = round(time.time() - t0)
    out.to_parquet(OUT / f"preds_{Y}.parquet", index=False)
    json.dump(info, open(OUT / f"info_{Y}.json", "w"))
    return info


def frozen_from_disc():
    fr = {}
    infos = [json.load(open(OUT / f"info_{Y}.json")) for Y in range(1977, 2004)]
    for m in MODELS[1:]:
        sels = [tuple(sorted(i[m]["sel"].items())) for i in infos]
        cfgs = Counter((dict(s)["num_leaves"], dict(s)["min_child_samples"]) for s in sels)
        nl, mcs = cfgs.most_common(1)[0][0]
        n_est = int(np.median([dict(s)["n_estimators"] for s in sels
                               if (dict(s)["num_leaves"], dict(s)["min_child_samples"]) == (nl, mcs)]))
        fr[m] = {"num_leaves": nl, "min_child_samples": mcs, "n_estimators": n_est,
                 "lr": dict(sels[0])["lr"]}
    json.dump(fr, open(OUT / "frozen_darwinex.json", "w"), indent=1)
    return fr


# ---------------------------------------------------------------------------
# Evaluación: carteras y costes
# ---------------------------------------------------------------------------
COST_BP = {"optimista": 5, "base": 8, "pesimista": 15}
FIN_ANUAL = {"cero": 0.0, "base": 1.5, "pesimista": 3.0}


def portfolio(P: pd.DataFrame, col: str, bands: bool) -> pd.DataFrame:
    """Long-short equiponderado dentro del universo. Con bandas: entra en el decil
    extremo y sale al dejar el quintil extremo."""
    rows, prev_l, prev_s, prev_w = [], set(), set(), pd.Series(dtype=float)
    for d, g in P.groupby("rdate"):
        r = g[col].rank(pct=True)
        ids = g.permno.values
        top10, bot10 = set(ids[r > 0.9]), set(ids[r <= 0.1])
        if bands:
            top20, bot20 = set(ids[r > 0.8]), set(ids[r <= 0.2])
            L = top10 | (prev_l & top20)
            S = bot10 | (prev_s & bot20)
        else:
            L, S = top10, bot10
        w = pd.Series({**{i: 1 / len(L) for i in L}, **{i: -1 / len(S) for i in S}})
        ret = g.set_index("permno").ret
        gross = float((w * ret.reindex(w.index)).sum())
        # los pesos del mes anterior derivan con los retornos; se ignora la deriva (aprox.)
        turn = float(w.sub(prev_w, fill_value=0).abs().sum()) if len(prev_w) else float(w.abs().sum())
        rows.append({"rdate": d, "gross": gross, "turnover": turn, "n_long": len(L), "n_short": len(S)})
        prev_l, prev_s, prev_w = L, S, w
    return pd.DataFrame(rows).set_index("rdate")


def evaluate():
    files = sorted(OUT.glob("preds_*.parquet"))
    P = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    cols = [c for c in P.columns if c.endswith("_u") or c.endswith("_6")]
    per = {"desc 1977-2003": ("1977-01-01", "2003-12-31"), "hold 2004-2016": ("2004-01-01", "2016-12-31")}
    res = []
    for pname, (a, b) in per.items():
        Q = P[(P.rdate >= a) & (P.rdate <= b)]
        if Q.empty:
            continue
        for c in cols:
            ic = Q.groupby("rdate")[[c, "ret"]].apply(lambda g: g[c].rank().corr(g.ret.rank()))
            row = {"periodo": pname, "modelo": c[:-2], "features": "rango universo" if c.endswith("_u") else "rango 600",
                   "IC": ic.mean(), "t_IC": ic.mean() / ic.std() * np.sqrt(len(ic))}
            for bands in (False, True):
                pf = portfolio(Q, c, bands)
                tag = "bandas" if bands else "deciles"
                row[f"{tag}_bruto_%mes"] = 100 * pf.gross.mean()
                row[f"{tag}_turnover"] = pf.turnover.mean()
                row[f"{tag}_Sharpe_bruto"] = sharpe(pf.gross)
                for cn, cb in COST_BP.items():
                    for fn, fa in FIN_ANUAL.items():
                        net = pf.gross - pf.turnover * cb / 1e4 - 2 * fa / 100 / 12
                        row[f"{tag}_Sharpe_{cn}_{fn}"] = sharpe(net)
                net_b = pf.gross - pf.turnover * COST_BP["base"] / 1e4 - 2 * FIN_ANUAL["base"] / 100 / 12
                sp = spanning(net_b)
                row[f"{tag}_alfa_base_%mes"], row[f"{tag}_t_alfa_base"] = sp["alpha_%mes"], sp["t_alpha"]
                if bands:
                    pf.assign(net_base=net_b).to_parquet(OUT / f"ls_{pname[:4]}_{c}.parquet")
            res.append(row)
            print(pname, c, f"IC {row['IC']:.3f} ({row['t_IC']:.1f})",
                  f"Sharpe bandas bruto {row['bandas_Sharpe_bruto']:.2f} base {row['bandas_Sharpe_base_base']:.2f}",
                  flush=True)
    R = pd.DataFrame(res)
    R.to_csv(TABLES / "f13_darwinex.csv", index=False)
    # diferencias pareadas frente a la regresión (IC por mes)
    diffs = []
    for pname, (a, b) in per.items():
        Q = P[(P.rdate >= a) & (P.rdate <= b)]
        if Q.empty:
            continue
        for f in ("_u", "_6"):
            base_ic = Q.groupby("rdate")[[f"lgbm_reg{f}", "ret"]].apply(
                lambda g: g.iloc[:, 0].rank().corr(g.ret.rank()))
            for m in ("lgbm_xendcg", "lgbm_lambdarank", "ols46"):
                ic = Q.groupby("rdate")[[f"{m}{f}", "ret"]].apply(
                    lambda g: g.iloc[:, 0].rank().corr(g.ret.rank()))
                d = ic - base_ic
                diffs.append({"periodo": pname, "features": f, "modelo": m, "dIC_vs_reg": d.mean(),
                              "t": d.mean() / d.std() * np.sqrt(len(d))})
    pd.DataFrame(diffs).to_csv(TABLES / "f13_darwinex_vs_regresion.csv", index=False)
    return R


def main():
    stage = os.environ.get("STAGE", "eval")
    if stage in ("disc", "hold"):
        df = load()
        X = df[CHARS].values.astype(np.float32)
        X6 = rerank_top(df)
        if stage == "disc":
            a, b = map(int, os.environ.get("YEARS", "1977-2003").split("-"))
            for Y in range(a, b + 1):
                if (OUT / f"info_{Y}.json").exists():
                    continue
                run_year(df, X, X6, Y)
        else:
            fr = frozen_from_disc()
            print("Congelados:", fr, flush=True)
            for Y in range(2004, 2017):
                if (OUT / f"info_{Y}.json").exists():
                    continue
                run_year(df, X, X6, Y, frozen=fr)
    else:
        evaluate()


if __name__ == "__main__":
    main()
