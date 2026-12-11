"""Piloto · paso 16: Q5-Q1 neutralizado por sector de cada característica, 1971-2021.

Une dos fuentes con la misma construcción:
  * 1971-08..2016-12: top 500 por LME de CPZ (descubrimiento hasta 2003 y holdout
    2004-2016), sector FF12 inferido (data/processed/sectors.parquet del proyecto
    principal; empieza en 1971-07 porque la inferencia necesita 24 meses).
  * 2017-02..2021-12: miembros reales del S&P 500 (AlgoSeek + EDGAR), sector FF12
    por SIC (p8_sectors); cada característica solo donde existe (≥ 100 acciones).
Neutralización: rango de la característica dentro del sector y mes, centrado; después
quintiles en todo el universo. Q5-Q1 equiponderado, orientado según la hipótesis,
bruto. Figura: retorno acumulado (suma de retornos mensuales) por característica.
"""
import importlib
import os
import sys
from pathlib import Path

os.environ["UNIVERSE"] = "sp500"
sys.path.insert(0, "/home/user/tfm_2a/src")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import BASE_PROC, CHARS, load_panel, sharpe
from hypotheses import HYP

p8 = importlib.import_module("p8_sectors")
ROOT = Path(__file__).resolve().parents[1]
PROC, RES = ROOT / "data" / "processed", ROOT / "results"
FIGD = RES / "figures"
FIGD.mkdir(exist_ok=True)
MIN_SEC, MIN_ALL = 5, 100
SPLIT = pd.Timestamp("2017-01-01")


def neutral_ls(d, c, sgn, id_col):
    d = d[["date", id_col, "sector", "ret", c]].dropna()
    n = d.groupby(["date", "sector"])[c].transform("size")
    d = d[n >= MIN_SEC].copy()
    d["s"] = d.groupby(["date", "sector"])[c].rank() / d.groupby(["date", "sector"])[c].transform("size") - 0.5
    d["s"] *= sgn
    out = {}
    for dt, g in d.groupby("date"):
        if len(g) < MIN_ALL:
            continue
        q = np.ceil(g.s.rank(method="first") / len(g) * 5)
        out[dt] = g.ret[q == 5].mean() - g.ret[q == 1].mean()
    return pd.Series(out)


def main():
    # CPZ top 500, 1967-2016 (con sector desde 1971-07)
    H = load_panel(None, cols=CHARS + ["permno", "ret"])
    H = H[H.rdate <= "2016-12-31"]
    S = pd.read_parquet(BASE_PROC / "sectors.parquet")[["date", "permno", "sector12"]].dropna()
    H = H.merge(S.rename(columns={"date": "rdate", "sector12": "sector"}), on=["rdate", "permno"], how="left")
    print(f"CPZ: {H.sector.notna().mean():.1%} filas con sector", flush=True)
    H["date"] = H.rdate
    # piloto
    P = pd.read_parquet(PROC / "chars_raw.parquet")
    P["sector"] = P.sec_id.map(p8.sectors())

    series = {}
    for c in CHARS:
        sgn = HYP.loc[c, "signo_esperado"] or 1
        a = neutral_ls(H, c, sgn, "permno")
        b = neutral_ls(P, c, sgn, "sec_id")
        series[c] = pd.concat([a, b]).sort_index()
        print(c, len(a), len(b), flush=True)
    L = pd.DataFrame(series)
    L.to_parquet(PROC / "q5q1_neutral_1971_2021.parquet")

    stats = pd.DataFrame({
        "Sharpe_1971_2003": L.loc[:"2003-12-31"].apply(lambda s: sharpe(s.dropna())),
        "Sharpe_2004_2016": L.loc["2004-01-01":"2016-12-31"].apply(lambda s: sharpe(s.dropna())),
        "Sharpe_2018_2021": L.loc["2018-01-01":].apply(lambda s: sharpe(s.dropna()) if s.loc["2018":].notna().sum() >= 24 else np.nan),
        "Sharpe_total": L.apply(lambda s: sharpe(s.dropna())),
        "ret_%mes_total": 100 * L.mean(),
    })
    stats.to_csv(RES / "p16_q5q1_neutral_sharpe.csv", float_format="%.3f")
    HOLD = pd.Timestamp("2004-01-01")

    order = stats.sort_values("Sharpe_total", ascending=False).index
    BLUE, INK, INK2, GRID = "#257de0", "#191919", "#666666", "#e7e7e7"
    fig, axes = plt.subplots(8, 6, figsize=(20, 24), sharex=True)
    cum = 100 * L.cumsum()
    lo, hi = np.nanmin(cum.values), np.nanmax(cum.values)
    for ax, c in zip(axes.flat, order):
        s = L[c].dropna()
        ax.axvspan(HOLD, SPLIT, color="#f3f3f3", lw=0)
        ax.axvspan(SPLIT, L.index.max(), color="#e2e2e2", lw=0)
        ax.axhline(0, color=INK2, lw=0.6)
        cs = (100 * s.cumsum()).reindex(L.index)  # huecos sin dato: la línea se corta
        ax.plot(cs.index, cs.values, color=BLUE, lw=1.6)
        ax.set_ylim(lo - 5, hi + 5)
        sgn = {1: "+", -1: "−", 0: "0"}[int(HYP.loc[c, "signo_esperado"])]
        r = stats.loc[c]
        f = lambda x: "–" if np.isnan(x) else f"{x:.2f}".replace(".", ",").replace("-", "−")
        ax.set_title(f"{c} ({sgn})\nSharpe 71–03 {f(r.Sharpe_1971_2003)} · 04–16 {f(r.Sharpe_2004_2016)} · 18–21 {f(r.Sharpe_2018_2021)}",
                     fontsize=8.5, color=INK, loc="left")
        ax.grid(axis="y", color=GRID, lw=0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(GRID)
        ax.tick_params(labelsize=7, colors=INK2)
    for ax in axes.flat[len(order):]:
        ax.axis("off")
    fig.suptitle("Q5−Q1 neutralizado por sector, retorno acumulado (% , suma de retornos mensuales brutos), "
                 "orientado según la hipótesis\n1971–2003 (fondo blanco, descubrimiento) y 2004–2016 (gris claro, holdout): top 500 de CPZ · "
                 "2017–2021 (gris oscuro): S&P 500 real (AlgoSeek + EDGAR). Ordenado por Sharpe del periodo completo.",
                 fontsize=13, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(FIGD / "p16_q5q1_neutral_1971_2021.png", dpi=110)
    print(stats.sort_values("Sharpe_total", ascending=False).round(2).to_string())


if __name__ == "__main__":
    main()
