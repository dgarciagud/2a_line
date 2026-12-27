"""p77: control barajado con 400 repeticiones y detalle por años."""
from p77_momentum_residual import *
BL, f = bloques(); L = []
for H, V, un, co, a, b in BL["PRINCIPAL"]:
    F = f[["m", "s", "h"]].reindex(H.index).values
    for m in pd.period_range(a, b, freq="M"):
        i = H.index.get_loc(m); c = un[m]; s, _ = puntua(H.values, F, i); L.append(V.values[i, c[np.isfinite(s[c]) & np.isfinite(V.values[i, c])]])
g = np.random.default_rng(11); Z = np.zeros((400, len(L)))
for j, r in enumerate(L):
    n = int(round(len(r) * .1))
    for k in range(400):
        q = g.permutation(r)[:2 * n]; Z[k, j] = .5 * (q[:n].mean() - q[n:].mean())
s = Z.mean(1) / Z.std(1, ddof=1) * 12 ** .5; print("barajado 400: media", s.mean().round(3), "desv", s.std().round(3), "error de la media", (s.std() / 20).round(3), "percentil del real antes de 2010 no aplica")
d = pd.read_csv(RES / "p77_series_PRINCIPAL.csv", index_col=0); d.index = pd.PeriodIndex(d.index, freq="M"); E = externas()
print(pd.DataFrame({"RES": d.RES.groupby(d.index.year).sum(), "TOT": d.TOT.groupby(d.index.year).sum(), "OSAPliq/2": E["OSAP liquidas RES"].groupby(E.index.year).sum() / 2, "JKPlarge/2": E["JKP large RES"].groupby(E.index.year).sum() / 2}).loc[1996:].mul(100).round(1).T.to_string())
print("2000-08", sh(d["2000":"2008-12"].RES), "peores meses", d.RES.nsmallest(6).round(3).to_dict())
for k in ("RES", "TOT"): print(k, "Sharpe 2000-2009 sin 2000-2002 ni 2009:", round(sh(d["2003":"2008-12"][k]), 2))
mix = d[["RES", "TOT"]]; print("meses positivos RES desde 2020-07", (d["2020-07":].RES > 0).mean().round(2), "neto", (d["2020-07":].RES_neto > 0).mean().round(2))
