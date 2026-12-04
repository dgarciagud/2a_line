"""Utilidades comunes del TFM, línea 2.A.

Rutas, carga de datos, estadísticos (Newey-West, IC, BH), carteras,
registro de intentos, DSR y PBO. Todo con semillas fijas.
"""
from __future__ import annotations

import itertools
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
BASE_PROC = ROOT / "data" / "processed"

# Universo: "all" (panel CPZ completo) o "sp500" (las TOP_N acciones de mayor
# capitalización cada mes, aproximación al S&P 500). Se elige con la variable de
# entorno UNIVERSE; la variante escribe todo en variants/<universo>/ y no toca
# los resultados del universo completo.
UNIVERSE = os.environ.get("UNIVERSE", "all")
TOP_N = int(os.environ.get("TOP_N", "500"))
SHARED_INPUTS = ["factors_ff.parquet", "factors_aqr.parquet", "jkp_themes.parquet",
                 "jkp_factors.parquet", "cz_ls.parquet", "ff_daily.parquet",
                 "ff49_vw.parquet", "fred_credit.parquet"]
if UNIVERSE == "all":
    PROC = BASE_PROC
    RES = ROOT / "results"
    LOGS = ROOT / "logs"
else:
    VAR = ROOT / "variants" / UNIVERSE
    PROC = VAR / "data" / "processed"
    RES = VAR / "results"
    LOGS = VAR / "logs"
TAB = RES / "tables"
FIG = RES / "figures"
for p in (PROC, TAB, FIG, LOGS):
    p.mkdir(parents=True, exist_ok=True)
if UNIVERSE != "all":
    for _f in SHARED_INPUTS:  # factores externos: comunes a todas las variantes
        if not (PROC / _f).exists() and (BASE_PROC / _f).exists():
            (PROC / _f).symlink_to(BASE_PROC / _f)

SEED = 42
# Periodos de la guía (2.A)
DISC_START, DISC_END = "1967-01-01", "2003-12-31"
HOLD_START, HOLD_END = "2004-01-01", "2016-12-31"
COST_BP = 10  # pb por unidad de turnover (una cara)

CHARS = ['A2ME', 'AC', 'AT', 'ATO', 'BEME', 'Beta', 'C', 'CF', 'CF2P', 'CTO', 'D2A',
         'D2P', 'DPI2A', 'E2P', 'FC2Y', 'IdioVol', 'Investment', 'Lev', 'LME', 'LT_Rev',
         'LTurnover', 'MktBeta', 'NI', 'NOA', 'OA', 'OL', 'OP', 'PCM', 'PM', 'PROF', 'Q',
         'r2_1', 'r12_2', 'r12_7', 'r36_13', 'Rel2High', 'Resid_Var', 'RNA', 'ROA', 'ROE',
         'S2P', 'SGA2S', 'Spread', 'ST_REV', 'SUV', 'Variance']


# --------------------------------------------------------------------------
# Carga
# --------------------------------------------------------------------------
def load_panel(period: str | None = None, cols=None) -> pd.DataFrame:
    if cols is not None:
        cols = list(dict.fromkeys(list(cols) + ["date", "rdate"]))
    if UNIVERSE != "all":
        _build_variant_panel()
    df = pd.read_parquet(PROC / "panel.parquet", columns=cols)
    # Los periodos se definen por el MES DEL RETORNO (rdate; en CPZ coincide con
    # la fecha de la fila), de modo que ninguna etiqueta del descubrimiento cae en
    # el holdout.
    if period == "disc":
        df = df[(df.rdate >= DISC_START) & (df.rdate <= DISC_END)]
    elif period == "hold":
        df = df[(df.rdate >= HOLD_START) & (df.rdate <= HOLD_END)]
    return df.reset_index(drop=True)


def _build_variant_panel() -> None:
    """Crea (una vez) el panel de la variante a partir del panel completo.

    sp500: cada mes se quedan las TOP_N acciones de mayor LME (rango de la
    capitalización conocida al formar la cartera, fin de t-1). El objetivo y los
    pesos se recalculan DENTRO del subuniverso: ret_dm, y_rank, n_t y w_t=1/N(t).
    Las características se re-rankean dentro del subuniverso (misma información,
    conocida al formar la cartera).
    """
    out = PROC / "panel.parquet"
    if out.exists():
        return
    if UNIVERSE != "sp500":
        raise ValueError(f"Universo desconocido: {UNIVERSE}")
    p = pd.read_parquet(BASE_PROC / "panel.parquet")
    r = p.groupby("date")["LME"].rank(method="first", ascending=False)
    p = p[r <= TOP_N].copy()
    # Rango de cada característica recalculado DENTRO del subuniverso, en
    # [-0.5, 0.5] como en CPZ (si no, LME y otras quedan concentradas en una cola
    # y los quintiles/terciles y la "mitad grande" pierden sentido).
    g = p.groupby("date")
    n = g["ret"].transform("size")
    for c in CHARS:
        p[c] = (g[c].rank(method="average") - 1) / (n - 1) - 0.5
    p["ret_dm"] = p.ret - p.groupby("date").ret.transform("mean")
    p["y_rank"] = p.groupby("date")["ret"].transform(rank_std)
    p["n_t"] = p.groupby("date")["ret"].transform("size")
    p["w_t"] = 1.0 / p["n_t"]
    p.sort_values(["date", "permno"]).reset_index(drop=True).to_parquet(out, index=False)


def load_factors() -> pd.DataFrame:
    """FF5 + UMD + ST_Rev + RF mensuales (en decimales), índice fin de mes."""
    return pd.read_parquet(PROC / "factors_ff.parquet")


# --------------------------------------------------------------------------
# Estadística
# --------------------------------------------------------------------------
def nw_lags(T: int) -> int:
    """Regla de Newey-West (1994): floor(4 (T/100)^(2/9))."""
    return int(np.floor(4 * (T / 100) ** (2 / 9)))


def nw_tstat(x, lags: int | None = None) -> tuple[float, float, float]:
    """Media, t de Newey-West y p bilateral de una serie temporal."""
    x = np.asarray(pd.Series(x).dropna(), dtype=float)
    T = len(x)
    if T < 5:
        return np.nan, np.nan, np.nan
    L = nw_lags(T) if lags is None else lags
    m = x.mean()
    e = x - m
    s = e @ e / T
    for l in range(1, L + 1):
        w = 1 - l / (L + 1)
        s += 2 * w * (e[l:] @ e[:-l]) / T
    se = np.sqrt(s / T)
    t = m / se if se > 0 else np.nan
    return m, t, 2 * (1 - stats.norm.cdf(abs(t)))


def nw_ols(y, X, lags: int | None = None):
    """OLS con errores HAC de Newey-West (statsmodels). Devuelve el resultado."""
    import statsmodels.api as sm
    X = sm.add_constant(X)
    L = nw_lags(len(y)) if lags is None else lags
    return sm.OLS(y, X, missing="drop").fit(cov_type="HAC", cov_kwds={"maxlags": L})


def bh_adjust(p) -> np.ndarray:
    """p ajustados de Benjamini-Hochberg."""
    p = np.asarray(p, float)
    n = len(p)
    o = np.argsort(p)
    adj = p[o] * n / np.arange(1, n + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    out = np.empty(n)
    out[o] = np.minimum(adj, 1)
    return out


def rank_std(s: pd.Series) -> pd.Series:
    """Rango estandarizado (media 0, desv. 1) dentro de una fecha."""
    r = s.rank(method="average")
    r = (r - r.mean())
    sd = r.std(ddof=0)
    return r / sd if sd > 0 else r * 0


def ic_by_date(df: pd.DataFrame, pred: str, target: str = "ret") -> pd.Series:
    """IC de Spearman por fecha."""
    def f(g):
        return stats.spearmanr(g[pred], g[target]).statistic
    return df.groupby("date")[[pred, target]].apply(f)


def fast_ic(dates: np.ndarray, pred: np.ndarray, y_rank: np.ndarray) -> pd.Series:
    """IC de Spearman rápido: rank de la predicción por fecha vs rank del objetivo.

    y_rank ya es el rango estandarizado por fecha del retorno.
    """
    d = pd.DataFrame({"date": dates, "p": pred, "y": y_rank})
    d["pr"] = d.groupby("date")["p"].rank()
    return d.groupby("date")[["pr", "y"]].apply(lambda g: np.corrcoef(g.pr, g.y)[0, 1])


def sharpe(x, periods: int = 12) -> float:
    x = pd.Series(x).dropna()
    return np.sqrt(periods) * x.mean() / x.std() if x.std() > 0 else np.nan


# --------------------------------------------------------------------------
# Carteras
# --------------------------------------------------------------------------
def quantile_portfolios(df: pd.DataFrame, signal: str, q: int = 10, ret: str = "ret",
                        by: str | None = None) -> pd.DataFrame:
    """Rentabilidad media equiponderada por cuantil de `signal` y fecha.

    Devuelve DataFrame fechas x cuantiles (1..q). Si `by` se pasa, hace la
    ordenación dentro de cada grupo (ordenación doble condicional) y promedia
    los grupos.
    """
    d = df[["date", signal, ret] + ([by] if by else [])].copy()
    keys = ["date"] + ([by] if by else [])
    d["q"] = d.groupby(keys)[signal].transform(
        lambda s: pd.qcut(s.rank(method="first"), q, labels=False) + 1)
    out = d.groupby(keys + ["q"])[ret].mean().unstack("q")
    if by:
        out = out.groupby("date").mean()
    return out


def long_short_weights(df: pd.DataFrame, signal: str, q: int = 10) -> pd.DataFrame:
    """Pesos equiponderados long (cuantil superior) / short (inferior), por fecha.

    Cada pata suma 1 en valor absoluto. Columnas: date, permno, w.
    """
    d = df[["date", "permno", signal]].copy()
    d["q"] = d.groupby("date")[signal].transform(
        lambda s: pd.qcut(s.rank(method="first"), q, labels=False) + 1)
    d = d[d.q.isin([1, q])]
    n = d.groupby(["date", "q"])["permno"].transform("count")
    d["w"] = np.where(d.q == q, 1.0, -1.0) / n
    return d[["date", "permno", "w"]]


def portfolio_returns(w: pd.DataFrame, df: pd.DataFrame, cost_bp: float = COST_BP,
                      ret: str = "ret") -> pd.DataFrame:
    """Retorno bruto, turnover y neto de una cartera long-short.

    El turnover se mide entre pesos objetivo consecutivos (ignorando la deriva
    intra-mes, aproximación estándar) como sum|w_t - w_{t-1}|.
    """
    m = w.merge(df[["date", "permno", ret]], on=["date", "permno"], how="left")
    gross = m.assign(c=m.w * m[ret]).groupby("date")["c"].sum()
    W = w.pivot_table(index="date", columns="permno", values="w", fill_value=0.0)
    turn = W.diff().abs().sum(axis=1)
    turn.iloc[0] = W.iloc[0].abs().sum()
    net = gross - turn * cost_bp / 1e4
    return pd.DataFrame({"gross": gross, "turnover": turn, "net": net})


# --------------------------------------------------------------------------
# Registro de intentos
# --------------------------------------------------------------------------
TRIALS_CSV = RES / "trial_registry.csv"
TRIALS_RET = RES / "trial_returns.parquet"


def log_trial(name: str, phase: str, ls_returns: pd.Series, info: dict | None = None):
    """Anota una variante probada y su serie mensual long-short fuera de muestra."""
    ls_returns = pd.Series(ls_returns).astype(float)
    row = {"trial": name, "phase": phase, "n_months": int(ls_returns.notna().sum()),
           "start": str(ls_returns.index.min())[:10], "end": str(ls_returns.index.max())[:10],
           "mean_m": ls_returns.mean(), "sharpe_ann": sharpe(ls_returns),
           "info": json.dumps(info or {}, default=str)}
    reg = pd.read_csv(TRIALS_CSV) if TRIALS_CSV.exists() else pd.DataFrame()
    reg = pd.concat([reg[reg.get("trial", pd.Series(dtype=str)) != name] if len(reg) else reg,
                     pd.DataFrame([row])], ignore_index=True)
    reg.to_csv(TRIALS_CSV, index=False)
    R = pd.read_parquet(TRIALS_RET) if TRIALS_RET.exists() else pd.DataFrame()
    R = R.drop(columns=[name], errors="ignore")
    # unión externa de fechas: una serie nueva (p. ej. del holdout) no debe perder
    # los meses que aún no existen en el índice del registro
    R = R.join(ls_returns.rename(name), how="outer")
    R.index.name = "rdate"
    R.sort_index().to_parquet(TRIALS_RET)


# --------------------------------------------------------------------------
# Sobreajuste: DSR (Bailey y López de Prado, 2014) y PBO (Bailey et al., 2017)
# --------------------------------------------------------------------------
EULER = 0.5772156649015329


def expected_max_sr(n_trials: int, var_sr: float) -> float:
    """Sharpe máximo esperado bajo H0 entre N intentos independientes."""
    n = max(n_trials, 2)
    z = stats.norm.ppf
    return np.sqrt(var_sr) * ((1 - EULER) * z(1 - 1 / n) + EULER * z(1 - 1 / (n * np.e)))


def deflated_sharpe(r, sr_trials, n_eff: int | None = None) -> dict:
    """DSR de la serie r (mensual) frente al conjunto de Sharpe de los intentos.

    sr_trials: Sharpe *mensuales* (no anualizados) de todos los intentos.
    n_eff: número efectivo de intentos (por defecto, el total).
    """
    r = pd.Series(r).dropna().values
    T = len(r)
    sr = r.mean() / r.std(ddof=1)
    g3 = stats.skew(r)
    g4 = stats.kurtosis(r, fisher=False)
    sr_trials = np.asarray(sr_trials, float)
    sr_trials = sr_trials[np.isfinite(sr_trials)]
    N = n_eff or len(sr_trials)
    sr0 = expected_max_sr(N, np.var(sr_trials, ddof=1))
    den = np.sqrt(1 - g3 * sr + (g4 - 1) / 4 * sr ** 2)
    dsr = stats.norm.cdf((sr - sr0) * np.sqrt(T - 1) / den)
    psr0 = stats.norm.cdf(sr * np.sqrt(T - 1) / den)
    return {"SR_m": sr, "SR_ann": sr * np.sqrt(12), "SR0_m": sr0, "N": N, "T": T,
            "skew": g3, "kurt": g4, "PSR(0)": psr0, "DSR": dsr}


def effective_n_trials(R: pd.DataFrame) -> float:
    """Número efectivo de intentos vía correlación media (López de Prado, 2018):
    N_eff = rho + (1 - rho) N."""
    C = R.corr().values
    N = C.shape[0]
    rho = (C.sum() - N) / (N * (N - 1))
    return float(rho + (1 - rho) * N)


def pbo_cscv(R: pd.DataFrame, S: int = 16, metric=None) -> dict:
    """Probabilidad de sobreajuste del backtest por CSCV.

    R: T x N retornos (sin NaN). Se divide en S bloques contiguos; para cada
    combinación de S/2 bloques como IS se elige el mejor por Sharpe IS y se mira
    su rango relativo OOS.
    """
    R = R.dropna(how="any")
    metric = metric or (lambda X: X.mean(0) / X.std(0, ddof=1))
    T, N = R.shape
    blocks = np.array_split(np.arange(T), S)
    X = R.values
    logits, deg = [], []
    for comb in itertools.combinations(range(S), S // 2):
        is_idx = np.concatenate([blocks[i] for i in comb])
        oos_idx = np.concatenate([blocks[i] for i in range(S) if i not in comb])
        m_is, m_oos = metric(X[is_idx]), metric(X[oos_idx])
        best = np.nanargmax(m_is)
        rank = stats.rankdata(m_oos)[best] / (N + 1)
        logits.append(np.log(rank / (1 - rank)))
        deg.append((m_is[best], m_oos[best]))
    logits = np.array(logits)
    deg = np.array(deg)
    return {"PBO": float((logits <= 0).mean()), "n_comb": len(logits), "N": N, "T": T,
            "median_logit": float(np.median(logits)),
            "slope_oos_on_is": float(np.polyfit(deg[:, 0], deg[:, 1], 1)[0]),
            "prob_oos_loss": float((deg[:, 1] < 0).mean())}
