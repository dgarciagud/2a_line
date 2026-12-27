"""p52, tercera parte: ¿empeoran nuestros datos con los años? Cobertura y parecido con JKP por tramos (misma construcción neutral a mercado y beta). Sin rentabilidades medias."""
from p52_auditoria import *  # noqa: F403

cc, cn = list(MAPA), list(MAPA.values())
GJ, _ = p31.jkp(); J = GJ["mega_large_media"]; dn = pd.read_csv(p31.RAW / "jkp" / "v0_factor_directions.csv").set_index("characteristic").direction
al = {"capx_gr": "capx_gr1"}
s_ = {k: v for d in c.TEMAS.values() for k, v in d.items()}
F, cob, sin = {}, [], []
for nom, x, A, PX, sector, _ in ref.segmentos():
    C, V = A.values, A.ffill().values
    dia = A.pct_change(fill_method=None).values
    sec = pd.Series(p39.sec_de(sector, A), A.columns)
    x = x.assign(seg=nom, anio=x.date.dt.year, fin=sec.reindex(x.ticker).isin(["Money", "Utils"]).values)
    cob.append(x[["anio", "fin"] + cn])
    for d, y in x.groupby("date"):
        i = A.index.get_loc(d); mes = pd.Period(d, "M") + 1
        f = np.flatnonzero(A.index.to_period("M") == mes)
        if not len(f): continue
        col = A.columns.get_indexer(y.ticker); o = np.isfinite(C[i, col]); y, col = y[o], col[o]
        X = np.column_stack([p32.rank_gauss(y[b]).fillna(0).values for b in cn])
        v = pd.Series(np.nanvar(dia[max(1, i - 41):i + 1][:, col], axis=0)); s = np.exp(.3 * p32.rank_gauss(v.fillna(v.median())).values)
        G = np.column_stack([np.ones(len(y)), y.beta_252d.rank(pct=True).fillna(.5).values]) / s[:, None]; Z = X - X.mean(0)
        W = (Z - G @ np.linalg.lstsq(G, Z, rcond=None)[0]) / s[:, None] / len(y)
        F[mes] = W.T @ np.nan_to_num(V[f[-1], col] / V[i, col] - 1)
F = pd.DataFrame(F, index=cc).T.sort_index()
ks = [k for k in cc if al.get(MAPA[k], MAPA[k]) in J]
Z = pd.DataFrame({k: J[al.get(MAPA[k], MAPA[k])] * dn[al.get(MAPA[k], MAPA[k])] for k in ks}).reindex(F.index)
w = pd.Series({k: s_[k] / sum(1 for q in s_ if TEMA[q] == TEMA[k]) for k in ks})
comp = lambda D: (D[ks] / D[ks].std()) @ w  # noqa: E731
p32s = pd.read_csv(RES / "p50_series.csv", index_col=0)["TODOS_V0"]; p32s.index = pd.PeriodIndex(p32s.index, freq="M")
a, b = comp(F), comp(Z)
for u, v in (("2012", "2016"), ("2017", "2021"), ("2022", "2025")):
    ok = b[u:v].dropna().index
    m1 = F.loc[ok, ks].corrwith(Z.loc[ok])
    OUT[f"{u}-{v}"] = {"meses": len(ok), "compuesto nuestro con JKP": a[ok].corr(b[ok]), "p32 con JKP": p32s.reindex(ok).corr(b[ok]), "mediana por característica": m1.median(), "peores": m1.nsmallest(5).round(2).to_dict()}
    print(u, v, OUT[f"{u}-{v}"])
g = pd.concat(cob); g["tramo"] = pd.cut(g.anio, [2010, 2016, 2021, 2030], labels=["2012-16", "2017-21", "2022-26"])
q = g.groupby(["tramo", "fin"], observed=True)[cn].agg(lambda v: v.notna().mean()).T
print(q[(q < .9).any(axis=1)].round(2).to_string()); print("filas en banca, seguros, inmobiliarias y servicios públicos", round(g.fin.mean(), 3))
OUT["cobertura"] = {f"{k[0]} {'finanzas y servicios públicos' if k[1] else 'resto'}": v.round(3).to_dict() for k, v in q.items()}
(RES / "p52_tiempo.json").write_text(json.dumps(OUT, indent=1, ensure_ascii=False, default=float))
