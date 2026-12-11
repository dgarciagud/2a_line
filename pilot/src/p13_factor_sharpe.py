"""Piloto · paso 13: Sharpe de cada característica como factor long-short, 2018-2021.

Miembros del S&P 500, cada característica solo donde existe. Carteras
equiponderadas orientadas según la hipótesis (signo 0 -> +): Q5-Q1 (quintiles) y
D10-D1 (deciles). Turnover = suma de |cambio de pesos| (cada pata suma 1).
Neto = bruto - turnover x 8 pb (escenario base del experimento Darwinex); además
se descuenta la financiación CFD base (2 x 1,5 % anual) en otra columna.
Comparación: Q5-Q1 y D10-D1 en el top 500 de CPZ, holdout 2004-2016 (rangos CPZ).
"""
import os, sys
from pathlib import Path
os.environ["UNIVERSE"] = "sp500"
sys.path.insert(0, "/home/user/tfm_2a/src")
import numpy as np
import pandas as pd
from common import CHARS, load_panel, nw_tstat, sharpe
from hypotheses import HYP

ROOT = Path(__file__).resolve().parents[1]
PROC, RES = ROOT / "data" / "processed", ROOT / "results"
TEST = ("2018-01-01", "2021-12-31")
COST, FIN = 8e-4, 2 * 0.015 / 12


def ls_series(df, c, q, sgn, id_col):
    rows, prev = [], pd.Series(dtype=float)
    for d, g in df[["date", id_col, c, "ret"]].dropna().groupby("date"):
        if len(g) < 100:
            continue
        r = g[c].rank(method="first") / len(g)
        k = np.ceil(r * q)
        hi, lo = (k == q), (k == 1)
        if sgn < 0:
            hi, lo = lo, hi
        w = pd.Series(0.0, index=g[id_col].values)
        w[g[id_col].values[hi.values]] = 1 / hi.sum()
        w[g[id_col].values[lo.values]] = -1 / lo.sum()
        w = w[w != 0]
        gross = float((w * g.set_index(id_col).ret.reindex(w.index)).sum())
        turn = float(w.sub(prev, fill_value=0).abs().sum()) if len(prev) else np.nan
        rows.append((d, gross, turn))
        prev = w
    return pd.DataFrame(rows, columns=["date", "gross", "turn"]).set_index("date")


def stats(s, tag):
    t_mean = s.turn.mean()
    net = s.gross - s.turn.fillna(t_mean) * COST
    return {f"{tag}_bruto_%mes": 100 * s.gross.mean(), f"{tag}_t": nw_tstat(s.gross, 3)[1],
            f"{tag}_Sharpe_bruto": sharpe(s.gross), f"{tag}_turnover": t_mean,
            f"{tag}_Sharpe_neto8pb": sharpe(net), f"{tag}_Sharpe_neto8pb_fin": sharpe(net - FIN)}


def main():
    raw = pd.read_parquet(PROC / "chars_raw.parquet")
    raw = raw[(raw.date >= TEST[0]) & (raw.date <= TEST[1])]
    hold = load_panel("hold", cols=CHARS + ["permno", "ret"]).rename(columns={"rdate": "date2"})
    hold["date"] = hold["date2"]
    rows = []
    for c in CHARS:
        sgn = HYP.loc[c, "signo_esperado"] or 1
        row = {"char": c, "signo": HYP.loc[c, "signo_esperado"]}
        for q, tag in [(5, "Q5Q1"), (10, "D10D1")]:
            s = ls_series(raw, c, q, sgn, "sec_id")
            if len(s) >= 24:
                row.update(stats(s, tag))
            h = ls_series(hold, c, q, sgn, "permno")
            row[f"{tag}_Sharpe_bruto_hold0416"] = sharpe(h.gross)
        rows.append(row)
        print(c, {k: round(v, 2) for k, v in row.items() if "Sharpe_bruto" in k}, flush=True)
    R = pd.DataFrame(rows).set_index("char").sort_values("D10D1_Sharpe_bruto", ascending=False)
    R.to_csv(RES / "p13_sharpe_factores.csv", float_format="%.4f")


if __name__ == "__main__":
    main()
