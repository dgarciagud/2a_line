"""p77: tablas del resultado a partir de data/processed/p77.pkl."""
import json, sys, numpy as np, pandas as pd
from p77_momentum_residual import *
from concurrent.futures import ProcessPoolExecutor
def barajado(s):
    d = corre(BL["PRINCIPAL"], f, .1, s); return sh(d.RES), sh(d.TOT)
if __name__ == "__main__":
    D, Q, E, f = pd.read_pickle(PR / "p77.pkl"); d = D["PRINCIPAL"]; o = {}
    print("meses", len(d), "huecos", len(pd.period_range(d.index[0], d.index[-1], freq="M")) - len(d))
    T = []
    for a, b in TR:
        x = d[a:b]; e = E[a:b]; e = e[e.index <= pd.Period("2025-12", "M")]
        T.append({"tramo": f"{a}..{b}", "n": x.n.mean(), "RES": sh(x.RES), "TOT": sh(x.TOT), "err": boot(x.RES), "RESneto": sh(x.RES_neto), "TOTneto": sh(x.TOT_neto), "RES%": x.RES.mean() * 1200, "volRES": x.RES.std() * 12 ** .5 * 100, "TOT%": x.TOT.mean() * 1200, "volTOT": x.TOT.std() * 12 ** .5 * 100,
                  "rotRES": x.RES_rot.mean(), "largo-media%": (x.RES_L - x.EW).mean() * 1200, "media-corto%": (x.EW - x.RES_S).mean() * 1200, "quintil": sh(Q[a:b].RES), **{k: sh(e[k].dropna()) for k in e if k.endswith("RES")}})
    T = pd.DataFrame(T).set_index("tramo").T; print(T.round(2).to_string()); o["tramos"] = T.to_dict()
    pri = {}
    for k in ("RES", "TOT", "RES_neto", "TOT_neto"):
        a, b = d.loc[:"2009-12", k], d.loc["2010-01":, k]; pri[k] = dict(antes=sh(a), e_a=boot(a), despues=sh(b), e_d=boot(b), dif=sh(b) - sh(a), e_dif=boot(a, b), todo=sh(d[k]))
        for y in ("2010", "2017"):
            pri[k][f"desde {y}"] = sh(d.loc[y:, k])
        z = d[k].loc["2010-01":]; w = (1 + z).cumprod(); pri[k]["caida_max_2010"] = float((w / w.cummax().clip(lower=1) - 1).min())
    print(pd.DataFrame(pri).round(2).T.to_string()); o["antes_despues"] = pri
    c = pd.concat([d[["RES", "TOT"]], E], axis=1); 
    for a, b in (("1970", "2016-12"), ("2017", "2020-06"), ("2020-07", "2025-12")):
        r = c[a:b].corr(); print(a, b, "corr con RES:", r.loc["RES", [k for k in r if k.endswith("RES") and k != "RES"]].round(2).to_dict(), "TOT:", r.loc["TOT", [k for k in r if k.endswith("TOT") and k != "TOT"]].round(2).to_dict()); o[f"corr {a}"] = r.loc["RES"].to_dict()
    for k in E:
        a, b = E.loc["1970":"2009-12", k].dropna(), E.loc["2010":, k].dropna(); print(k, "antes", round(sh(a), 2), "despues", round(sh(b), 2), "2017-25", round(sh(E.loc["2017":, k].dropna()), 2), "error dif", round(boot(a, b), 2)); o[k] = [sh(a), sh(b)]
    s = D["SP500"]; m = d.index.intersection(s.index); print("SP500 2013-16", [round(sh(s.loc["2013":"2016-12", k]), 2) for k in ("RES", "TOT", "RES_neto")], "800 mismo", [round(sh(d.loc["2013-02":"2016-12", k]), 2) for k in ("RES", "TOT", "RES_neto")]); print("SP500 2017-2020.06", round(sh(s["2017":"2020-06"].RES), 2), "2020.07-26", {k: round(sh(s.loc["2020-07":, k]), 2) for k in ("RES", "TOT", "RES_neto")}, "corr con lista", round(s.RES["2020-07":].corr(d.RES["2020-07":]), 2))
    print("lista por año", {y: (round(g.RES.sum() * 100, 1), round(g.TOT.sum() * 100, 1)) for y, g in d["2017":].groupby(d["2017":].index.year)})
    import statsmodels.api as sm
    for a, b in (("1970", "2009-12"), ("2010", "2026-10")):
        for k in ("RES", "TOT"):
            z = pd.concat([d[k], f[["m", "s", "h"]]], axis=1)[a:b].dropna(); r = sm.OLS(z[k], sm.add_constant(z[["m", "s", "h"]])).fit(cov_type="HAC", cov_kwds={"maxlags": 6}); print(a, k, "alfa %/año", round(r.params["const"] * 1200, 2), "t", round(r.tvalues["const"], 2), "R2", round(r.rsquared, 2)); o[f"alfa {a} {k}"] = [r.params["const"] * 1200, r.tvalues["const"]]
    BL, f = bloques()
    with ProcessPoolExecutor(4) as ex: b = np.array(list(ex.map(barajado, range(12))))
    print("barajado media", b.mean(0).round(3), "desv", b.std(0).round(3)); o["barajado"] = b.mean(0).tolist()
    json.dump(o, open(RES / "p77_resultado.json", "w"), indent=1, default=float)
