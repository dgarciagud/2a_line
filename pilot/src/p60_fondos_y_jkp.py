"""p60 (2ª parte), descriptivo: temas y características JKP en grandes, y fondos reales netos de comisiones. Los fondos son una lista corta elegida por conocidos (sesgo de supervivencia)."""
import json
import re
import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import p31_diagnostico as D
from p60_factores_recientes import R, ff, met, tabla

G, tema = D.jkp()
X = G["mega_large_media"]
T = pd.DataFrame({t: X[[c for c in X if tema.get(c) == t]].mean(axis=1) for t in sorted(set(tema.values()))})
Q = (("1990", "2011"), ("2012", "2016"), ("2017", "2020"), ("2021", "2025"))
print("=== JKP temas (media de mega y grandes), Sharpe bruto\n", tabla(T, Q).to_string())
c = tabla(X, Q)
c["tema"] = c.index.map(tema)
print("\nmejores características 2021-2025 (a posteriori)\n", c.sort_values("2021-2025", ascending=False).head(12).to_string())
print("t>2 en 2021-2025:", int((c["2021-2025"] * 5 ** .5 > 2).sum()), "de", len(c), "| t<-2:", int((c["2021-2025"] * 5 ** .5 < -2).sum()))
print("persistencia del Sharpe entre características (Spearman):", {f"{a}->{b}": round(c[a].corr(c[b], method="spearman"), 2) for a, b in (("1990-2011", "2012-2016"), ("2012-2016", "2017-2020"), ("2017-2020", "2021-2025"), ("1990-2011", "2021-2025"))})
print("igual peso de los 13 temas:", {f"{a}-{b}": round(met(T.div(T.std()).mean(axis=1).loc[a:b]), 2) for a, b in Q})

F = ff("F-F_Research_Data_5_Factors_2x3")
Y = {}
for f in sorted((R / "p60").glob("y_*.json")):
    r = json.load(open(f))["chart"]["result"][0]
    s = pd.Series(r["indicators"]["adjclose"][0]["adjclose"], index=pd.to_datetime(r["timestamp"], unit="s").to_period("M"))
    Y[f.stem[2:]] = s[~s.index.duplicated()].pct_change()
Y = pd.DataFrame(Y).loc[:"2026-10"]
E = Y.sub(F.RF, axis=0)
print("\n=== Fondos neutrales, exceso sobre letras, netos de comisiones")
o = {}
for k in ("QMNIX", "VMNFX", "BDMIX", "QSPIX", "QLEIX", "BTAL"):
    e = E[k].dropna()
    o[k] = {"desde": str(e.index[0]), **{f"{a}-{b}": round(met(e.loc[a:b]), 2) for a, b in (("2012", "2017"), ("2018", "2020"), ("2021", "2026"))}, "todo": round(met(e), 2), "vol %": round(e.std() * 1200 ** .5 * 100 ** .5 / 1, 1) if False else round(e.std() * 12 ** .5 * 100, 1), "beta": round(e.cov(F["Mkt-RF"].reindex(e.index)) / F["Mkt-RF"].reindex(e.index).var(), 2)}
print(pd.DataFrame(o).T.to_string())
print("\n=== ETF de factor contra SPY, % anual y ratio de información")
o = {}
for k in ("MTUM", "QUAL", "VLUE", "USMV", "RSP"):
    e = (Y[k] - Y.SPY).dropna()
    o[k] = {f"{a}-{b}": f"{e.loc[a:b].mean()*1200:.1f} ({met(e.loc[a:b]):.2f})" for a, b in (("2014", "2020"), ("2021", "2026"))}
print(pd.DataFrame(o).T.to_string())
print((((1 + Y.loc["2018":]).groupby(Y.loc["2018":].index.year).prod() - 1) * 100).round(1).T.to_string())
