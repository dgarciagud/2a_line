"""p60 (3ª parte), descriptivo: p32 y sus variantes ya publicadas frente a fondos y temas brutos, mismas fechas. Nada nuevo se ajusta. El índice de los CSV ya es el mes del rendimiento (p32_multitema.py:378 suma 1; comprobado: la correlación con los temas JKP es máxima sin desplazar)."""
import io
import contextlib
import numpy as np
import pandas as pd
with contextlib.redirect_stdout(io.StringIO()):
    import p60_fondos_y_jkp as J
from p60_factores_recientes import met

res = J.R.parents[1] / "results"
def lee(f):
    d = pd.read_csv(res / f, index_col=0)
    d.index = pd.PeriodIndex(d.index.astype(str), freq="M")
    return d
p, q = lee("p53_series.csv"), lee("p45_series_netas.csv")
S = pd.DataFrame({"p32 TODOS": p.TODOS_reparado, "p32 DARWINEX": p.LISTA_DARWINEX_reparado, "R2 TODOS": q.TODOS_R2, "R3 TODOS": q.TODOS_R3, "R2 DARWINEX": q.LISTA_DARWINEX_R2, "R3 DARWINEX": q.LISTA_DARWINEX_R3})
S["JKP 13 temas (bruto)"] = J.T.mean(axis=1)
for k in ("VMNFX", "QMNIX", "BDMIX"):
    S[k] = J.E[k]
V = (("2012", "2016"), ("2017", "2020"), ("2021", "2026"))
print(pd.DataFrame({**{f"{a}-{b}": S.loc[a:b].apply(met) for a, b in V}, "vol% 21+": S["2021":].std() * 12 ** .5 * 100, "%anual 21+": S["2021":].mean() * 1200}).round(2).to_string())
for lag in (-1, 0, 1):
    print("corr p32 desplazado", lag, S["2021":].corrwith(S["p32 TODOS"].shift(lag)["2021":]).round(2)[["JKP 13 temas (bruto)", "VMNFX", "QMNIX", "BDMIX"]].to_dict())
print((S.groupby(S.index.year).sum() * 100).round(1).T.to_string())
