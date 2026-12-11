"""Piloto · paso 15: características neutralizadas por sector, 2018-2021.

Neutralización estándar de la señal: en cada mes, la característica se convierte
en rango dentro de su sector, centrado (rango/n - 0,5). Así cada sector tiene la
misma distribución de la señal y desaparece la apuesta entre sectores. Después
se trabaja con TODO el S&P 500 a la vez:
  * IC de Spearman y de Pearson de la señal neutralizada con el retorno, y con el
    retorno neutralizado (retorno menos la media de su sector en el mes).
  * Q5-Q1 sobre la señal neutralizada (quintiles en todo el universo),
    equiponderado; Sharpe bruto y neto a 8 pb sin financiación (Darwinex Zero).
Comparación con la señal sin neutralizar (p13). Orientado según la hipótesis.
"""
import importlib, os, sys
from pathlib import Path
os.environ["UNIVERSE"] = "sp500"
sys.path.insert(0, "/home/user/tfm_2a/src")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from common import CHARS, nw_tstat, sharpe
from hypotheses import HYP

p8 = importlib.import_module("p8_sectors")
ROOT = Path(__file__).resolve().parents[1]
PROC, RES = ROOT / "data" / "processed", ROOT / "results"
TEST = ("2018-01-01", "2021-12-31")
MIN_N, COST = 5, 8e-4


def ic(d, x, y, method):
    return d.groupby("date")[[x, y]].apply(lambda g: g[x].corr(g[y], method=method))


def main():
    raw = pd.read_parquet(PROC / "chars_raw.parquet")
    raw = raw[(raw.date >= TEST[0]) & (raw.date <= TEST[1])].copy()
    raw["sector"] = raw.sec_id.map(p8.sectors())
    raw = raw.dropna(subset=["sector", "ret"])
    raw["ret_n"] = raw.ret - raw.groupby(["date", "sector"]).ret.transform("mean")
    rows = []
    for c in CHARS:
        sgn = HYP.loc[c, "signo_esperado"] or 1
        d = raw[["date", "sec_id", "sector", "ret", "ret_n", c]].dropna().copy()
        if d.date.nunique() < 24:
            continue
        n = d.groupby(["date", "sector"])[c].transform("size")
        d = d[n >= MIN_N].copy()
        d["s"] = sgn * (d.groupby(["date", "sector"])[c].rank() / d.groupby(["date", "sector"])[c].transform("size") - 0.5)
        d["s_raw"] = sgn * d[c]
        row = {"char": c, "signo": HYP.loc[c, "signo_esperado"]}
        for lab, x, y, meth in [("Spearman_sin", "s_raw", "ret", "spearman"),
                                ("Spearman_neutral", "s", "ret", "spearman"),
                                ("Spearman_neutral_retneutral", "s", "ret_n", "spearman"),
                                ("Pearson_neutral", "s", "ret", "pearson"),
                                ("Pearson_neutral_retneutral", "s", "ret_n", "pearson")]:
            m, t, _ = nw_tstat(ic(d, x, y, meth).values, lags=3)
            row[f"IC_{lab}"], row[f"t_{lab}"] = m, t
        # Q5-Q1 con la señal neutralizada, quintiles en todo el universo
        d["q"] = d.groupby("date").s.transform(lambda v: np.ceil(v.rank(method="first") / len(v) * 5))
        out, prev = [], pd.Series(dtype=float)
        for dt, g in d.groupby("date"):
            L, S = g[g.q == 5], g[g.q == 1]
            w = pd.concat([pd.Series(1 / len(L), index=L.sec_id), pd.Series(-1 / len(S), index=S.sec_id)])
            gross = float((w * g.set_index("sec_id").ret.reindex(w.index)).sum())
            out.append((gross, float(w.sub(prev, fill_value=0).abs().sum()) if len(prev) else np.nan))
            prev = w
        pf = pd.DataFrame(out, columns=["gross", "turn"])
        row["Q5Q1_neutral_Sharpe_bruto"] = sharpe(pf.gross)
        row["Q5Q1_neutral_Sharpe_neto8pb"] = sharpe(pf.gross - pf.turn.fillna(pf.turn.mean()) * COST)
        row["Q5Q1_neutral_turnover"] = pf.turn.mean()
        rows.append(row)
        print(c, f"sin {row['IC_Spearman_sin']:.3f} ({row['t_Spearman_sin']:.1f}) neutral {row['IC_Spearman_neutral']:.3f} ({row['t_Spearman_neutral']:.1f})", flush=True)
    R = pd.DataFrame(rows).set_index("char")
    g13 = pd.read_csv(RES / "p13_sharpe_factores.csv", index_col=0)
    R["Q5Q1_sin_Sharpe_bruto"] = g13["Q5Q1_Sharpe_bruto"]
    R["Q5Q1_sin_Sharpe_neto8pb"] = g13["Q5Q1_Sharpe_neto8pb"]
    R.sort_values("t_Spearman_neutral", ascending=False).to_csv(RES / "p15_factores_neutralizados.csv", float_format="%.4f")


if __name__ == "__main__":
    main()
