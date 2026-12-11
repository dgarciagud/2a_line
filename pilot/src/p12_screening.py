"""Piloto · paso 12: cribado univariante (fase 1) en el periodo más reciente.

Universo: miembros reales del S&P 500 (AlgoSeek + EDGAR), meses de retorno
2018-01..2021-12 (2017 queda fuera porque faltan ventanas de 12 meses).
Cada característica se usa solo donde existe (sin imputar): rango por mes entre
las acciones con dato.

Para cada característica:
  * IC de Spearman: corr(rango de x, rango del retorno) por mes.
  * IC de Pearson, dos versiones:
      - "valores": corr(x, retorno) con ambos winsorizados al 1 %/99 % en cada mes.
        Mide si la relación es lineal en magnitudes; sensible a los extremos.
      - "rango-retorno": corr(rango de x, retorno sin transformar). Es la
        versión comparable con CPZ, que solo trae rangos.
  * t de Newey-West (3 retardos), p unilateral en el sentido de la hipótesis,
    BH y Bonferroni sobre las características evaluables.
  * Q5-Q1 equiponderado con t NW.
Comparación: IC de Spearman y Pearson (rango-retorno) en la variante top 500 de
CPZ, descubrimiento 1967-2003 (tabla de fase 1) y holdout 2004-2016.
"""
import os
import sys
from pathlib import Path

os.environ["UNIVERSE"] = "sp500"
sys.path.insert(0, "/home/user/tfm_2a/src")
import numpy as np
import pandas as pd

from common import CHARS, TAB as SP_TAB, bh_adjust, load_panel, nw_tstat
from hypotheses import HYP

ROOT = Path(__file__).resolve().parents[1]
PROC, RES = ROOT / "data" / "processed", ROOT / "results"
TEST = ("2018-01-01", "2021-12-31")
MIN_N = 100  # acciones con dato en el mes para calcular el IC


def corr_cols(g, c):
    x, r = g[c], g["ret"]
    ok = x.notna() & r.notna()
    if ok.sum() < MIN_N:
        return pd.Series({"sp": np.nan, "pv": np.nan, "pr": np.nan, "q": np.nan})
    x, r = x[ok], r[ok]
    rx = x.rank()
    lo, hi = x.quantile([0.01, 0.99])
    rlo, rhi = r.quantile([0.01, 0.99])
    xw, rw = x.clip(lo, hi), r.clip(rlo, rhi)
    q = np.ceil(rx / len(rx) * 5)
    return pd.Series({"sp": rx.corr(r.rank()), "pv": xw.corr(rw), "pr": rx.corr(r),
                      "q": r[q == 5].mean() - r[q == 1].mean()})


def p_one_sided(m, pv, s):
    if s == 0 or np.isnan(pv):
        return pv
    return pv / 2 if np.sign(m) == s else 1 - pv / 2


def cpz_hold():
    """IC de Spearman y Pearson (rango-retorno) en el holdout top 500 de CPZ."""
    p = load_panel("hold", cols=CHARS + ["permno", "ret"])
    out = {}
    for c in CHARS:
        g = p.groupby("rdate")
        sp = g[[c, "ret"]].apply(lambda d: d[c].corr(d.ret.rank()))
        pr = g[[c, "ret"]].apply(lambda d: d[c].corr(d.ret))
        out[c] = {"IC_Spearman_hold": sp.mean(), "t_Spearman_hold": nw_tstat(sp)[1],
                  "IC_Pearson_hold": pr.mean(), "t_Pearson_hold": nw_tstat(pr)[1]}
    return pd.DataFrame(out).T


def main():
    raw = pd.read_parquet(PROC / "chars_raw.parquet")
    raw = raw[(raw.date >= TEST[0]) & (raw.date <= TEST[1])]
    rows, series = [], {}
    for c in CHARS:
        S = raw.groupby("date")[[c, "ret"]].apply(lambda g: corr_cols(g, c)).dropna(how="all")
        s_exp = HYP.loc[c, "signo_esperado"]
        row = {"char": c, "tema_jkp": HYP.loc[c, "tema_jkp"], "signo_esperado": s_exp,
               "meses": len(S), "cobertura_%": 100 * raw[c].notna().mean()}
        if len(S) < 24:
            rows.append(row)
            continue
        for k, lab in [("sp", "Spearman"), ("pv", "Pearson_valores"), ("pr", "Pearson_rango")]:
            m, t, pv = nw_tstat(S[k].dropna(), lags=3)
            row[f"IC_{lab}"], row[f"t_{lab}"] = m, t
            row[f"p_{lab}"] = p_one_sided(m, pv, s_exp)
        row["pct_meses_Spearman>0"] = 100 * (S.sp > 0).mean()
        m, t, _ = nw_tstat(S.q.dropna(), lags=3)
        row["Q5-Q1_%mes"], row["t_Q5-Q1"] = 100 * m, t
        rows.append(row)
        series[c] = S
    R = pd.DataFrame(rows).set_index("char")
    ev = R["IC_Spearman"].notna()
    for lab in ("Spearman", "Pearson_valores"):
        R.loc[ev, f"pBH_{lab}"] = bh_adjust(R.loc[ev, f"p_{lab}"].values)
        R.loc[ev, f"pBonf_{lab}"] = np.minimum(R.loc[ev, f"p_{lab}"] * ev.sum(), 1)
        ok = (R.signo_esperado == 0) | (np.sign(R[f"IC_{lab}"]) == R.signo_esperado)
        R[f"pasa_{lab}"] = ev & ok & ((R[f"t_{lab}"].abs() >= 2) | (R[f"pBH_{lab}"] < 0.05))
        R[f"contradice_{lab}"] = ev & ~ok & (R[f"t_{lab}"].abs() >= 2)

    # comparación con CPZ top 500
    f1 = pd.read_csv(SP_TAB / "f1_cribado_46.csv", index_col=0)
    R["IC_Spearman_desc_top500"] = f1["IC_medio"]
    R["t_Spearman_desc_top500"] = f1["t_NW_IC"]
    R["pasa_desc_top500"] = f1["PASA_CRIBADO"]
    R = R.join(cpz_hold())
    R = R.sort_values("t_Spearman", key=lambda s: -s.abs())
    R.to_csv(RES / "p12_cribado_reciente.csv", float_format="%.4f")
    print(R[["signo_esperado", "cobertura_%", "IC_Spearman", "t_Spearman", "IC_Pearson_valores",
             "t_Pearson_valores", "IC_Pearson_rango", "t_Pearson_rango", "Q5-Q1_%mes", "t_Q5-Q1",
             "IC_Spearman_hold", "t_Spearman_hold", "IC_Spearman_desc_top500", "t_Spearman_desc_top500"]]
          .round(3).to_string())
    print("Pasan Spearman:", list(R.index[R.pasa_Spearman]))
    print("Pasan Pearson valores:", list(R.index[R.pasa_Pearson_valores]))
    print("Contradicen (Spearman):", list(R.index[R.contradice_Spearman]))
    print("BH<5% Spearman:", list(R.index[R.pBH_Spearman < 0.05]), " Pearson:", list(R.index[R.pBH_Pearson_valores < 0.05]))


if __name__ == "__main__":
    main()
