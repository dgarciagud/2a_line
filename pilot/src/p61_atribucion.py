"""p61: misma atribución que p60 para fondos comparables con acciones directas de EE. UU."""
import json
import warnings
import numpy as np
import pandas as pd
import p60_atribucion as B
from p60_factores_recientes import ff
warnings.filterwarnings("ignore")
D0 = B.D
B.D = D0.parent / "p61"
sh = B.sh
mk = ff("F-F_Research_Data_5_Factors_2x3")["Mkt-RF"]
real = pd.read_csv(B.R / "results/p61_series_exceso.csv", index_col=0)
real.index = pd.PeriodIndex(real.index, freq="M")
NR = {"MDT": "Federated MDT MN", "Steward": "Steward EMN", "Glenmede": "Glenmede Quant LS", "JPM": "JPM Research MN", "AXS": "AXS/Cognios MN (2)", "ConvLS": "Convergence LS ETF", "VMNFX": "Vanguard MN"}
import p32_referencia_v2 as ref
niv = {tr: a.ffill().groupby(a.index.to_period("M")).last() for tr, x, a, px, sec, fe in ref.segmentos()[1:]}
par = pd.read_parquet(D0 / "temas.parquet", columns=["ticker", "date", "cik", "tramo"])
par["mes"] = par.date.dt.to_period("M")
o = []
dz = set(json.loads((D0 / "dz.json").read_text()))
for f in NR:
    B.D = D0 if f == "VMNFX" else D0.parent / "p61"
    S, E, Rr, C, W, sin = B.analiza(f)
    S = S["2021":]
    q = pd.concat([x[3].assign(m=x[0]) for x in W])
    X = pd.concat([x[2] for x in W])
    P = X.mul(q.w.reindex(X.index), axis=0).loc[:, lambda d: d.columns >= pd.Period("2021-01")]
    g = {"todo": q.w != 0, "dentro": q.dentro, "fuera": ~q.dentro, "darwinex": q.tk.isin(dz)}
    r = dict(fondo=f, n=len(S), corr=S.replica.corr(real[NR[f]].reindex(S.index)), SR_real=sh(real[NR[f]].reindex(S.index)))
    for k, m in g.items():
        s = P[m.reindex(P.index).values].sum()
        br = q[m & (q.m >= pd.Period("2020-12"))].groupby("m").w.apply(lambda v: v.abs().sum()).mean()
        b = s.cov(mk.reindex(s.index)) / mk.reindex(s.index).var()
        a = s - b * mk.reindex(s.index)
        r |= {f"{k}_bruto": br, f"{k}_%": a.mean() * 1200 / br, f"{k}_SR": sh(a)}
    O = []
    for c, t, XX, gg in W:
        z = par[par.mes == gg.corte.dt.to_period("M").iloc[0]].drop_duplicates("cik").set_index("cik")
        a = niv[z.tramo.iloc[0]]
        for m in XX.columns:
            if m in a.index and m >= pd.Period("2021-01"):
                x = (a.loc[m] / a.loc[m - 1] - 1).reindex(z.ticker.reindex(t.index)).fillna(0).values
                O.append(dict(m=m, senal=t.senal @ x, resto=(t.intra - t.senal) @ x))
    O = pd.DataFrame(O).set_index("m")
    r |= {"dentro: temas_SR": sh(O.senal), "dentro: resto_SR": sh(O.resto)}
    o.append(r)
    S.to_csv(B.R / f"results/p61_{f}_replica.csv")
T = pd.DataFrame(o).set_index("fondo").round(2)
print("Desde 2021, bruto de costes, quitada la beta; % anual por 100 de bruto")
print(T.T.to_string())
T.to_csv(B.R / "results/p61_atribucion.csv")
