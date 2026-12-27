"""p60, descriptivo y bruto: ¿qué factores han funcionado en grandes de EE. UU. en los últimos años? Kenneth French (hasta 2026-10) y JKP grandes/megacaps (hasta 2025-12). Sin selección ni estrategia."""
import glob
import re
from pathlib import Path
import numpy as np
import pandas as pd
R = Path(__file__).resolve().parents[1] / "data/raw"
P = (("2000", "2011"), ("2012", "2016"), ("2017", "2020"), ("2021", "2026"))


def ff(f):
    """Primera tabla mensual (ponderada por capitalización) de un fichero de French."""
    L = (R / "p60" / f"{f}.csv").read_text(encoding="latin1").splitlines()
    i = next(k for k, l in enumerate(L) if l.startswith(",") or re.match(r"^\s*,", l))
    F = []
    for l in L[i + 1:]:
        if not re.match(r"^\s*\d{6}\s*,", l):
            break
        F.append([float(x) for x in l.split(",")])
    d = pd.DataFrame(F, columns=["m"] + [c.strip() for c in L[i].split(",")[1:]])
    d.index = pd.PeriodIndex(d.m.astype(int).astype(str), freq="M")
    return d.drop(columns="m").where(lambda x: x > -99) / 100


def met(x):
    x = x.dropna()
    return x.mean() / x.std() * 12 ** .5 if len(x) > 24 else np.nan


def tabla(D, P=P):
    T = pd.DataFrame({f"{a}-{b}": D.loc[a:b].apply(met) for a, b in P})
    r = D["2021":]
    T["% anual 2021+"] = r.mean() * 1200
    T["error Sharpe 2021+"] = (12 / r.notna().sum()) ** .5
    return T.round(2)


def grandes():
    q = {"Valor (B/M)": ("6_Portfolios_2x3", "BIG HiBM", "BIG LoBM"), "Rentabilidad operativa": ("6_Portfolios_ME_OP_2x3", "BIG HiOP", "BIG LoOP"), "Inversión": ("6_Portfolios_ME_INV_2x3", "BIG LoINV", "BIG HiINV"),
         "Momentum 12-2": ("6_Portfolios_ME_Prior_12_2", "BIG HiPRIOR", "BIG LoPRIOR"), "Reversión 1 mes": ("6_Portfolios_ME_Prior_1_0", "BIG LoPRIOR", "BIG HiPRIOR")}
    out = {k: ff(f)[a] - ff(f)[b] for k, (f, a, b) in q.items()}
    for k, f in {"Beta baja": "BETA", "Volatilidad baja": "VAR", "Vol. residual baja": "RESVAR", "Devengos bajos": "AC", "Emisión neta baja": "NI"}.items():
        d = ff(f"25_Portfolios_ME_{f}_5x5")
        c = [x for x in d if x.startswith("BIG") or x.startswith("ME5")]
        lo, hi = c[-5] if k != "Emisión neta baja" else c[0], c[-1]
        out[k] = d[lo] - d[hi]
        if k == "Devengos bajos" or k == "Emisión neta baja":
            print("   columnas usadas", k, lo, hi, c)
    return pd.DataFrame(out), ff("F-F_Research_Data_5_Factors_2x3")


if __name__ == "__main__":
    G, F = grandes()
    print("=== French, grandes (por encima de la mediana de NYSE)\n", tabla(G).to_string())
    for c in ("Beta baja", "Volatilidad baja", "Vol. residual baja"):
        x = pd.concat([G[c], F["Mkt-RF"]], axis=1).dropna()["2021":]
        b = np.polyfit(x.iloc[:, 1], x.iloc[:, 0], 1)
        e = x.iloc[:, 0] - b[0] * x.iloc[:, 1]
        print("  neutral a mercado desde 2021:", c, "Sharpe", round(met(e), 2))
    print("por año, % \n", (G["2019":].groupby(G["2019":].index.year).sum() * 100).round(1).T.to_string())
    G.to_csv(R.parents[1] / "results/p60_french_grandes.csv")
