"""Piloto · paso 14: cada característica analizada dentro de cada sector, 2018-2021.

Miembros del S&P 500, sector FF12 por SIC (p8_sectors). Cada característica solo
donde existe. Un sector cuenta en un mes si tiene al menos MIN_N acciones con dato.

  * IC de Spearman dentro de cada sector y mes -> media y t NW por (característica, sector).
  * IC intra-sector agregado: media de los IC de los sectores ponderada por nº de
    acciones, por mes (equivale a medir la señal tras neutralizar el sector).
  * Comparación con el IC global (sin neutralizar).
  * Cartera Q5-Q1 neutral por sector: quintiles dentro de cada sector, largos y
    cortos equiponderados en total; Sharpe bruto y neto a 8 pb sin financiación
    (Darwinex Zero), frente a la Q5-Q1 global (p13).
Todo orientado según la hipótesis (signo 0 -> +).
"""
import importlib
import os
import sys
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
MIN_N = 15
COST = 8e-4


def main():
    raw = pd.read_parquet(PROC / "chars_raw.parquet")
    raw = raw[(raw.date >= TEST[0]) & (raw.date <= TEST[1])].copy()
    raw["sector"] = raw.sec_id.map(p8.sectors())
    raw = raw.dropna(subset=["sector", "ret"])
    print("Acciones/mes por sector:", raw.groupby(["date", "sector"]).size().groupby("sector").mean().round(0).to_dict())

    cell, summ = [], []
    for c in CHARS:
        sgn = HYP.loc[c, "signo_esperado"] or 1
        d = raw[["date", "sec_id", "sector", "ret", c]].dropna()
        if d.empty or d.date.nunique() < 24:
            continue
        d["n"] = d.groupby(["date", "sector"])[c].transform("size")
        d = d[d.n >= MIN_N].copy()
        d["rx"] = d.groupby(["date", "sector"])[c].rank()
        d["rr"] = d.groupby(["date", "sector"]).ret.rank()
        ic = d.groupby(["date", "sector"])[["rx", "rr"]].apply(lambda g: g.rx.corr(g.rr)) * sgn
        n = d.groupby(["date", "sector"]).size()
        # por sector
        for s, x in ic.groupby(level="sector"):
            if len(x) < 24:
                continue
            m, t, _ = nw_tstat(x.values, lags=3)
            cell.append({"char": c, "sector": s, "IC_orientado": m, "t": t, "meses": len(x),
                         "acciones_mes": n.xs(s, level="sector").mean()})
        # agregado intra-sector (ponderado por n)
        w = (ic * n).groupby(level="date").sum() / n.groupby(level="date").sum()
        mi, ti, _ = nw_tstat(w.values, lags=3)
        # IC global (sin neutralizar), mismo universo
        g = d.groupby("date")[[c, "ret"]].apply(lambda x: x[c].rank().corr(x.ret.rank())) * sgn
        mg, tg, _ = nw_tstat(g.values, lags=3)
        # Q5-Q1 neutral por sector
        d["q"] = np.ceil(d.rx / d.n * 5)
        if sgn < 0:
            d["q"] = 6 - d.q
        rows, prev = [], pd.Series(dtype=float)
        for dt, x in d.groupby("date"):
            L, S = x[x.q == 5], x[x.q == 1]
            wt = pd.concat([pd.Series(1 / len(L), index=L.sec_id), pd.Series(-1 / len(S), index=S.sec_id)])
            gross = float((wt * x.set_index("sec_id").ret.reindex(wt.index)).sum())
            turn = float(wt.sub(prev, fill_value=0).abs().sum()) if len(prev) else np.nan
            rows.append((gross, turn))
            prev = wt
        pf = pd.DataFrame(rows, columns=["gross", "turn"])
        net = pf.gross - pf.turn.fillna(pf.turn.mean()) * COST
        secs = [r for r in cell if r["char"] == c]
        summ.append({"char": c, "signo": HYP.loc[c, "signo_esperado"],
                     "IC_global": mg, "t_global": tg, "IC_intrasector": mi, "t_intrasector": ti,
                     "sectores": len(secs), "sectores_IC>0": sum(r["IC_orientado"] > 0 for r in secs),
                     "sectores_t>=2": sum(r["t"] >= 2 for r in secs),
                     "sectores_t<=-2": sum(r["t"] <= -2 for r in secs),
                     "mejor_sector": max(secs, key=lambda r: r["t"])["sector"] if secs else None,
                     "t_mejor": max(r["t"] for r in secs) if secs else np.nan,
                     "Q5Q1_neutral_Sharpe_bruto": sharpe(pf.gross), "Q5Q1_neutral_Sharpe_neto8pb": sharpe(net),
                     "Q5Q1_neutral_turnover": pf.turn.mean()})
        print(c, f"global {mg:.3f} ({tg:.1f})  intra {mi:.3f} ({ti:.1f})", flush=True)

    C = pd.DataFrame(cell)
    C.to_csv(RES / "p14_ic_por_sector_detalle.csv", index=False, float_format="%.4f")
    C.pivot(index="char", columns="sector", values="IC_orientado").to_csv(RES / "p14_ic_matriz.csv", float_format="%.4f")
    C.pivot(index="char", columns="sector", values="t").to_csv(RES / "p14_t_matriz.csv", float_format="%.2f")
    S = pd.DataFrame(summ).set_index("char")
    g13 = pd.read_csv(RES / "p13_sharpe_factores.csv", index_col=0)
    S["Q5Q1_global_Sharpe_bruto"] = g13["Q5Q1_Sharpe_bruto"]
    S["Q5Q1_global_Sharpe_neto8pb"] = g13["Q5Q1_Sharpe_neto8pb"]
    S = S.sort_values("t_intrasector", ascending=False)
    S.to_csv(RES / "p14_factores_intrasector.csv", float_format="%.4f")


if __name__ == "__main__":
    main()
