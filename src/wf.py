"""Motor walk-forward y evaluación (fases 3, 4 y 5).

walk-forward anual: para predecir el año Y se entrena con los meses de retorno
de [Y-10, Y-1], eliminando el último mes (purga = 1 mes = horizonte).
Los hiperparámetros se eligen SOLO dentro del entrenamiento: los 2 últimos
años de la ventana (separados por 1 mes de purga) actúan de validación interna;
después se reentrena con toda la ventana. Pesos 1/N(t) en todos los modelos.
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from common import COST_BP, SEED, load_factors, nw_ols, nw_tstat, sharpe

TRAIN_YEARS = 10
INNER_VAL_YEARS = 2


# ---------------------------------------------------------------------------
# Modelos
# ---------------------------------------------------------------------------
def _ic(pred, y, dates) -> float:
    d = pd.DataFrame({"d": dates, "p": pred, "y": y})
    d["p"] = d.groupby("d")["p"].rank()
    return d.groupby("d")[["p", "y"]].apply(lambda g: np.corrcoef(g.p, g.y)[0, 1]).mean()


def ridge_fit(X, y, w, alpha):
    Xc = np.column_stack([np.ones(len(X)), X])
    W = w / w.mean()
    A = Xc.T @ (Xc * W[:, None])
    A[1:, 1:] += alpha * np.eye(X.shape[1])
    return np.linalg.solve(A, Xc.T @ (W * y))


class FMLewellen:
    """Fama-MacBeth como predictor: media de los coeficientes mensuales pasados."""
    name = "FM-Lewellen"

    def fit(self, X, y, w, dates, **_):
        bs = []
        for d in np.unique(dates):
            m = dates == d
            Xc = np.column_stack([np.ones(m.sum()), X[m]])
            bs.append(np.linalg.lstsq(Xc, y[m], rcond=None)[0])
        self.b = np.mean(bs, axis=0)
        self.params = {}
        return self

    def predict(self, X):
        return self.b[0] + X @ self.b[1:]


class WOLS:
    name = "OLS agrupada ponderada"

    def fit(self, X, y, w, dates, **_):
        self.b = ridge_fit(X, y, w, 0.0)
        self.params = {}
        return self

    def predict(self, X):
        return self.b[0] + X @ self.b[1:]


class Ridge:
    name = "Ridge"
    GRID = [1e1, 1e3, 1e4, 1e5, 1e6]

    def __init__(self, alpha=None):
        self.alpha = alpha

    def fit(self, X, y, w, dates, Xv=None, yv=None, dv=None):
        if self.alpha is None:
            scores = {a: _ic(np.column_stack([np.ones(len(Xv)), Xv]) @ ridge_fit(X, y, w, a), yv, dv)
                      for a in self.GRID}
            self.sel = max(scores, key=scores.get)
            self.scores = scores
        else:
            self.sel = self.alpha
        self.params = {"alpha": self.sel}
        return self

    def refit(self, X, y, w):
        self.b = ridge_fit(X, y, w, self.sel)
        return self

    def predict(self, X):
        return self.b[0] + X @ self.b[1:]


class LGBM:
    name = "LightGBM"
    GRID = [dict(num_leaves=7, min_child_samples=2000), dict(num_leaves=31, min_child_samples=1000)]
    BASE = dict(learning_rate=0.03, subsample=0.7, subsample_freq=1, colsample_bytree=0.7,
                reg_lambda=1.0, n_estimators=1500, verbose=-1, n_jobs=4, random_state=SEED)

    def __init__(self, params=None):
        self.fixed = params

    def fit(self, X, y, w, dates, Xv=None, yv=None, dv=None):
        import lightgbm as lgb
        if self.fixed is None:
            best = None
            for g in self.GRID:
                m = lgb.LGBMRegressor(**{**self.BASE, **g})
                m.fit(X, y, sample_weight=w / w.mean(), eval_set=[(Xv, yv)],
                      callbacks=[lgb.early_stopping(100, verbose=False)])
                it = max(m.best_iteration_, 50)
                sc = _ic(m.predict(Xv, num_iteration=it), yv, dv)
                if best is None or sc > best[0]:
                    best = (sc, {**g, "n_estimators": int(it * (1 + INNER_VAL_YEARS / TRAIN_YEARS))})
            self.sel = best[1]
        else:
            self.sel = self.fixed
        self.params = self.sel
        return self

    def refit(self, X, y, w):
        import lightgbm as lgb
        self.m = lgb.LGBMRegressor(**{**self.BASE, **self.sel})
        self.m.fit(X, y, sample_weight=w / w.mean())
        return self

    def predict(self, X):
        return self.m.predict(X)


class RF:
    name = "Random forest"
    P = dict(n_estimators=200, max_depth=8, min_samples_leaf=500, max_features=0.5,
             max_samples=0.25, n_jobs=4, random_state=SEED)

    def fit(self, X, y, w, dates, **_):
        from sklearn.ensemble import RandomForestRegressor
        self.m = RandomForestRegressor(**self.P).fit(X, y, sample_weight=w / w.mean())
        self.params = {k: v for k, v in self.P.items() if k != "n_jobs"}
        return self

    def predict(self, X):
        return self.m.predict(X)


class EBM:
    name = "EBM"
    P = dict(interactions=0, max_bins=64, outer_bags=4, inner_bags=0, learning_rate=0.02,
             max_rounds=2000, early_stopping_rounds=100, n_jobs=4, random_state=SEED)
    N_SUB = 150_000

    def fit(self, X, y, w, dates, **_):
        from interpret.glassbox import ExplainableBoostingRegressor
        rng = np.random.default_rng(SEED)
        idx = rng.choice(len(X), size=min(self.N_SUB, len(X)), replace=False, p=w / w.sum())
        self.m = ExplainableBoostingRegressor(**self.P).fit(X[idx], y[idx])
        self.params = {k: v for k, v in self.P.items() if k != "n_jobs"} | {"subsample_w": self.N_SUB}
        return self

    def predict(self, X):
        return self.m.predict(X)


MODELS = {"fm": FMLewellen, "wols": WOLS, "ridge": Ridge, "lgbm": LGBM, "rf": RF, "ebm": EBM}


# ---------------------------------------------------------------------------
# Walk-forward
# ---------------------------------------------------------------------------
def walk_forward(df: pd.DataFrame, feats: list, model: str, first_year: int, last_year: int,
                 fixed_params=None, keep_models=False, verbose=True):
    """Predicciones fuera de muestra para las filas con año de rdate en [first, last].

    df debe contener rdate, y_rank, w_t y las columnas `feats`.
    Devuelve (Series de predicciones indexada como df, dict de info por año).
    """
    years = df.rdate.dt.year.values
    rd = df.rdate.values
    X_all = df[feats].values.astype(np.float32)
    y_all = df["y_rank"].values
    w_all = df["w_t"].values
    pred = pd.Series(np.nan, index=df.index)
    info, fitted = {}, {}
    for Y in range(first_year, last_year + 1):
        t0 = time.time()
        tr = (years >= Y - TRAIN_YEARS) & (years <= Y - 1)
        last = rd[tr].max()
        tr &= rd != last  # purga de 1 mes
        te = years == Y
        cls = MODELS[model]
        m = cls(fixed_params) if (fixed_params is not None and model in ("ridge", "lgbm")) else \
            (cls() if model in ("ridge", "lgbm") else cls())
        kw = {}
        if model in ("ridge", "lgbm") and fixed_params is None:
            # validación interna: últimos 2 años de la ventana, con 1 mes de purga
            cut = np.datetime64(f"{Y - INNER_VAL_YEARS}-01-01")
            fit_i = tr & (rd < cut)
            last_fit = rd[fit_i].max()
            fit_i &= rd != last_fit
            val_i = tr & (rd >= cut)
            m.fit(X_all[fit_i], y_all[fit_i], w_all[fit_i], rd[fit_i],
                  Xv=X_all[val_i], yv=y_all[val_i], dv=rd[val_i])
            m.refit(X_all[tr], y_all[tr], w_all[tr])
        elif model in ("ridge", "lgbm"):
            m.fit(None, None, None, None)
            m.refit(X_all[tr], y_all[tr], w_all[tr])
        else:
            m.fit(X_all[tr], y_all[tr], w_all[tr], rd[tr])
        pred[te] = m.predict(X_all[te])
        info[Y] = {"params": m.params, "n_train": int(tr.sum()), "secs": round(time.time() - t0, 1)}
        if keep_models:
            fitted[Y] = m
        if verbose:
            print(f"  [{model}] {Y}: n_train={tr.sum():,} {json.dumps(m.params, default=str)} ({time.time()-t0:.0f}s)", flush=True)
    return (pred, info, fitted) if keep_models else (pred, info)


# ---------------------------------------------------------------------------
# Evaluación
# ---------------------------------------------------------------------------
def ic_series(df: pd.DataFrame, pred: pd.Series) -> pd.Series:
    m = pred.notna()
    d = pd.DataFrame({"rdate": df.rdate[m], "p": pred[m], "y": df.y_rank[m]})
    d["p"] = d.groupby("rdate")["p"].rank()
    return d.groupby("rdate")[["p", "y"]].apply(lambda g: np.corrcoef(g.p, g.y)[0, 1])


def decile_ls(df: pd.DataFrame, pred: pd.Series, q: int = 10, cost_bp: float = COST_BP,
              mask: pd.Series | None = None) -> pd.DataFrame:
    """Long-short equiponderado decil superior - inferior, por mes de retorno.

    Turnover = sum |w_t - w_{t-1}| entre pesos objetivo (cada pata suma 1).
    Neto = bruto - turnover * cost_bp. Si `mask` se da, se restringe el universo
    (p. ej. mitad grande por LME, proxy de la versión por capitalización).
    """
    m = pred.notna() if mask is None else (pred.notna() & mask)
    d = pd.DataFrame({"rdate": df.rdate[m], "permno": df.permno[m], "p": pred[m], "ret": df.ret[m]})
    d["q"] = d.groupby("rdate")["p"].transform(
        lambda s: np.ceil(s.rank(method="first") / len(s) * q))
    d = d[d.q.isin([1, q])].copy()
    n = d.groupby(["rdate", "q"])["permno"].transform("count")
    d["w"] = np.where(d.q == q, 1.0, -1.0) / n
    gross = (d.w * d.ret).groupby(d.rdate).sum()
    W = d.pivot_table(index="rdate", columns="permno", values="w", fill_value=0.0)
    turn = W.diff().abs().sum(axis=1)
    turn.iloc[0] = W.iloc[0].abs().sum()
    long = d[d.q == q].groupby("rdate").ret.mean()
    short = d[d.q == 1].groupby("rdate").ret.mean()
    return pd.DataFrame({"gross": gross, "turnover": turn, "net": gross - turn * cost_bp / 1e4,
                         "long": long, "short": short})


def spanning(ls: pd.Series, factors=("Mkt-RF", "SMB", "HML", "RMW", "CMA", "UMD")) -> dict:
    F = load_factors()
    d = pd.concat([ls.rename("y"), F[list(factors)]], axis=1, join="inner").dropna()
    r = nw_ols(d.y, d[list(factors)])
    out = {"alpha_%mes": 100 * r.params["const"], "t_alpha": r.tvalues["const"], "R2": r.rsquared,
           "T": int(r.nobs)}
    for f in factors:
        out[f"b_{f}"] = r.params[f]
        out[f"t_{f}"] = r.tvalues[f]
    return out


def summarize(name: str, ic: pd.Series, ls: pd.DataFrame) -> dict:
    m, t, _ = nw_tstat(ic)
    return {"modelo": name, "IC_medio": m, "t_NW_IC": t, "IC_sd": ic.std(),
            "ICIR_anual": m / ic.std() * np.sqrt(12), "pct_IC>0": (ic > 0).mean(),
            "LS_bruto_%mes": 100 * ls.gross.mean(), "t_LS": nw_tstat(ls.gross)[1],
            "Sharpe_bruto": sharpe(ls.gross), "Sharpe_neto": sharpe(ls.net),
            "turnover_medio": ls.turnover.mean(), "max_drawdown_neto": max_dd(ls.net)}


def max_dd(r: pd.Series) -> float:
    c = (1 + r.fillna(0)).cumprod()
    return float((c / c.cummax() - 1).min())
