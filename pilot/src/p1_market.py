"""Piloto S&P 500 · paso 1: panel mensual y características de mercado (AlgoSeek 2017-2021).

Fuente: data/equities/market/sp500/daily_bars.parquet del repositorio de S. Jansen
(AlgoSeek). Solo contiene cada acción mientras pertenece al S&P 500, así que la
composición histórica viene implícita (sin sesgo de supervivencia).
  * Precio continuo con dividendos: adj_close = close * adj_factor (factor
    acumulado de splits y dividendos en efectivo).
  * Volumen comparable en el tiempo: volume / vol_adj_factor.

Convención temporal (la de CPZ, verificada en su panel): la fila (acción, mes t)
lleva el retorno del mes t y características conocidas al cierre de t-1. Una
acción entra en la fila t si cotiza en el índice el último día de t-1.

Ventanas de retorno identificadas exactamente en el panel CPZ (rango 1,000):
ST_REV = t-1; r2_1 = t-2; r12_2 = t-12..t-2; r12_7 = t-12..t-7;
r36_13 = t-36..t-13; LT_Rev = t-60..t-13.
El resto (volatilidades, betas, Spread, SUV, Rel2High) siguen las definiciones
habituales de Freyberger, Neuhierl y Weber (2020); no se pueden validar contra
CPZ porque no hay solapamiento temporal (CPZ termina en 2016).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BARS = Path("/home/user/mlft/data/equities/market/sp500/daily_bars.parquet")
FFD = Path("/home/user/tfm_2a/data/processed/ff_daily.parquet")
OUT = ROOT / "data" / "processed"


def corwin_schultz(h: np.ndarray, l: np.ndarray) -> np.ndarray:
    """Spread de Corwin y Schultz (2012) diario a partir de máximos y mínimos de dos días."""
    beta = np.log(h[1:] / l[1:]) ** 2 + np.log(h[:-1] / l[:-1]) ** 2
    hh = np.maximum(h[1:], h[:-1]); ll = np.minimum(l[1:], l[:-1])
    gamma = np.log(hh / ll) ** 2
    k = 3 - 2 * np.sqrt(2)
    alpha = (np.sqrt(2 * beta) - np.sqrt(beta)) / k - np.sqrt(gamma / k)
    s = 2 * (np.exp(alpha) - 1) / (1 + np.exp(alpha))
    return np.r_[np.nan, np.maximum(s, 0)]


def ols_resid(y, X):
    X1 = np.c_[np.ones(len(X)), X]
    b, *_ = np.linalg.lstsq(X1, y, rcond=None)
    return b, y - X1 @ b


def main():
    d = pd.read_parquet(BARS)
    d["date"] = pd.to_datetime(d.date)
    d = d.sort_values(["sec_id", "date"]).reset_index(drop=True)
    d["px"] = d.close * d.adj_factor
    d["H"] = d.high * d.adj_factor
    d["L"] = d.low * d.adj_factor
    d["vol_n"] = d.volume / d.vol_adj_factor
    days = np.sort(d.date.unique())
    dpos = {t: i for i, t in enumerate(days)}
    d["di"] = d.date.map(dpos)
    # retorno diario solo entre días hábiles consecutivos del índice
    g = d.groupby("sec_id")
    d["r"] = np.where(g.di.diff() == 1, d.px / g.px.shift(1) - 1, np.nan)
    ff = pd.read_parquet(FFD)
    ff.index = pd.to_datetime(ff.index)
    d = d.join(ff[["mkt", "smb", "hml", "rf"]], on="date")
    d["ym"] = d.date.dt.to_period("M")

    # ---- retorno mensual total (fin de mes a fin de mes) ----
    last = d.groupby(["sec_id", "ym"]).agg(px=("px", "last"), date=("date", "last"),
                                           symbol=("symbol", "last"))
    month_last_day = d.groupby("ym").date.max()
    last["en_indice_fin_mes"] = last.date.values == month_last_day.reindex(last.index.get_level_values(1)).values
    P = last.px.unstack("sec_id")
    R = P / P.shift(1) - 1  # mes t respecto al cierre de t-1 (NaN si no estaba en t-1)
    L = np.log1p(R)

    def cum(a, b):
        return np.expm1(L.shift(a).rolling(b - a + 1, min_periods=b - a + 1).sum())

    feats = {"ST_REV": R.shift(1), "r2_1": R.shift(2), "r12_2": cum(2, 12), "r12_7": cum(7, 12),
             "r36_13": cum(13, 36), "LT_Rev": cum(13, 60)}

    # ---- características diarias, calculadas al cierre de cada mes m (se usan en m+1) ----
    rows = []
    months = sorted(d.ym.unique())
    for sid, x in d.groupby("sec_id"):
        x = x.reset_index(drop=True)
        cs = corwin_schultz(x.H.values, x.L.values)
        cs[np.r_[True, np.diff(x.di.values) != 1]] = np.nan
        x["cs"] = cs
        x["ex"] = x.r - x.rf
        for m, xm in x.groupby("ym"):
            end = xm.index[-1]
            w12 = x.loc[max(0, end - 251):end]
            out = {"sec_id": sid, "ym": m}
            rr = xm.dropna(subset=["ex", "mkt"])
            if len(rr) >= 15:
                out["Variance"] = rr.r.var()
                _, e = ols_resid(rr.ex.values, rr[["mkt", "smb", "hml"]].values)
                out["Resid_Var"] = e.var()
            out["Spread"] = xm.cs.mean() if xm.cs.notna().sum() >= 10 else np.nan
            w = w12.dropna(subset=["ex", "mkt"])
            if len(w) >= 120:
                b, e = ols_resid(w.ex.values, w[["mkt"]].values)
                out["Beta"] = b[1]
                out["IdioVol"] = e.std()
                # Frazzini-Pedersen: correlación con retornos de 3 días (hasta 3 años) x ratio de volatilidades (1 año)
                w36 = x.loc[max(0, end - 755):end].dropna(subset=["r", "mkt"])
                if len(w36) >= 250:
                    ri = np.log1p(w36.r).rolling(3).sum(); rm = np.log1p(w36.mkt + w36.rf).rolling(3).sum()
                    rho = np.corrcoef(ri[2:], rm[2:])[0, 1]
                    out["MktBeta"] = rho * w.r.std() / (w.mkt + w.rf).std()
            if len(w12) >= 200:
                out["Rel2High"] = x.px.iloc[end] / w12.px.max()
            # SUV (Garfinkel, 2009): volumen del mes frente al esperado dado |r+| y |r-|, estimado en los 60 días previos al mes
            st = xm.index[0]
            est = x.loc[max(0, st - 60):st - 1].dropna(subset=["r"])
            cur = xm.dropna(subset=["r"])
            if len(est) >= 40 and len(cur) >= 10:
                Xe = np.c_[est.r.clip(lower=0), (-est.r).clip(lower=0)]
                b, e = ols_resid(est.vol_n.values, Xe)
                Xc = np.c_[np.ones(len(cur)), cur.r.clip(lower=0), (-cur.r).clip(lower=0)]
                ec = cur.vol_n.values - Xc @ b
                out["SUV"] = ec.mean() / e.std() if e.std() > 0 else np.nan
            out["vol_mes"] = xm.volume.sum()          # volumen bruto del mes (para LTurnover)
            out["close_fin_mes"] = xm.close.iloc[-1]  # precio bruto (para capitalización)
            out["vol_adj_factor_fin_mes"] = xm.vol_adj_factor.iloc[-1]
            rows.append(out)
    D = pd.DataFrame(rows).set_index(["ym", "sec_id"]).sort_index()
    # se usan en el mes siguiente
    D = D.groupby(level="sec_id").shift(0)
    D.index = D.index.set_levels(D.index.levels[0] + 1, level=0)

    panel = R.stack().rename("ret").to_frame()
    panel.index.names = ["ym", "sec_id"]
    for k, v in feats.items():
        s = v.stack(); s.index.names = ["ym", "sec_id"]
        panel[k] = s
    panel = panel.join(D, how="left")
    # símbolo y pertenencia al índice al cierre de t-1 (fecha de formación)
    prev = last[["symbol", "en_indice_fin_mes"]].copy()
    prev.index = prev.index.set_levels(prev.index.levels[1] + 1, level=1)
    prev = prev.swaplevel().sort_index()
    prev.index.names = ["ym", "sec_id"]
    panel = panel.join(prev.rename(columns={"symbol": "symbol_formacion", "en_indice_fin_mes": "en_indice_formacion"}))
    panel = panel[panel.en_indice_formacion.fillna(False)].drop(columns="en_indice_formacion")
    panel = panel.reset_index()
    panel["date"] = panel.ym.dt.to_timestamp("M")
    panel.to_parquet(OUT / "market_panel.parquet", index=False)
    cov = panel.drop(columns=["ym", "sec_id", "date", "symbol_formacion"]).notna().groupby(panel.date.dt.year).mean()
    print(panel.shape, panel.date.min().date(), panel.date.max().date())
    print(panel.groupby("date").size().describe())
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(cov.round(2).T)
    cov.T.to_csv(ROOT / "results" / "p1_cobertura_mercado.csv", float_format="%.3f")


if __name__ == "__main__":
    sys.exit(main())
