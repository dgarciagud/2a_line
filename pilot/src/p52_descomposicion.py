"""p52, segunda parte: empresas frente a características, empresas ausentes en CPZ y huecos de cobertura. Solo parecido y cobertura."""
from p52_auditoria import *  # noqa: F403

x, A, PX, sector, R = nuestro()
p = cpz()
t = enlaza(p, R)
sec = pd.Series(p39.sec_de(sector, A), A.columns)
# ¿faltan de verdad? distancia de la mejor pareja de las no enlazadas
a = p.pivot(index="mes", columns="permno", values="ret"); b = R.reindex(a.index)
A0, B0, Ma, Mb = np.nan_to_num(a.values), np.nan_to_num(b.values), np.isfinite(a.values) * 1., np.isfinite(b.values) * 1.
com = Ma.T @ Mb
dif = ((A0 ** 2).T @ Mb + Ma.T @ (B0 ** 2) - 2 * A0.T @ B0) / np.maximum(com, 1); dif[com < 6] = np.inf
d = pd.Series(np.sqrt(dif.min(0)), b.columns)
usadas = x.ticker.unique()
no = [k for k in usadas if k not in t.index]
print("tickers usados", len(usadas), "no enlazados", len(no), "| distancia de la mejor pareja: enlazados p95", round(d[[k for k in usadas if k in t.index]].quantile(.95), 4), "no enlazados p5/p50", d[no].quantile([.05, .5]).round(4).tolist())
g = pd.DataFrame({"sec": sec[usadas], "en_CPZ": [k in t.index for k in usadas]})
print("presentes en CPZ por sector", g.groupby("sec").en_CPZ.agg(["size", "mean"]).round(2).T.to_string())
print("empresas por mes en CPZ", int(p.groupby("mes").size().mean()))
print("cobertura propia por sector\n", x.assign(s=sec[x.ticker].values).groupby("s")[["gp_at", "ebit_sale", "oaccruals_at", "ope_be", "op_at", "capx_gr", "sale_me", "at_turnover", "cowc_gr1a"]].agg(lambda v: v.notna().mean()).round(2).to_string())
# 2x2 con la misma construcción (vol e inversión iguales): empresas comunes, características de cada base
Fc, l0 = carteras_cpz()
x["permno"] = x.ticker.map(t)
j = x.dropna(subset=["permno"]).merge(p, on=["permno", "mes"], suffixes=("", "_c"))
j = j[j.puesto <= 500]
def cart(g, cols, ret):
    X = np.column_stack([p32.rank_gauss(g[c_]).fillna(0).values for c_ in cols]); bb = 1 + g.Beta.rank(pct=True).values - .5
    s = np.exp(.3 * p32.rank_gauss(g.Variance).values); G = np.column_stack([np.ones(len(g)), bb]) / s[:, None]; Z = X - X.mean(0)
    return ((Z - G @ np.linalg.lstsq(G, Z, rcond=None)[0]) / s[:, None] / len(g)).T @ g[ret].values
cc, cn = list(MAPA), list(MAPA.values())
q = p[p.puesto <= 500]
V = {"CPZ, sus 500": pd.DataFrame({k: cart(g, cc, "ret") for k, g in q.groupby("mes")}, index=cc).T,
     "CPZ, empresas comunes": pd.DataFrame({k: cart(g, cc, "ret") for k, g in j.groupby("mes")}, index=cc).T,
     "nuestras características, empresas comunes": pd.DataFrame({k: cart(g, cn, "ret") for k, g in j.groupby("mes")}, index=cc).T}
Fn, _ = carteras_nuestras(x.drop(columns="permno"), A, sector, R, l0)
V["nuestra base completa"] = Fn
T = pd.DataFrame({k: v @ l0 for k, v in V.items()})
print("empresas comunes por mes", round(j.groupby("mes").size().mean())); print(T.corr().round(2).to_string())
S = pd.DataFrame({k: v["r12_2"] for k, v in V.items()}); print("solo momentum\n", S.corr().round(2).to_string())
OUT["descomposicion"] = T.corr().to_dict()
# compuesto de JKP con las mismas 26 características y los mismos pesos
GJ, _ = p31.jkp(); J = GJ["mega_large_media"]; dn = pd.read_csv(p31.RAW / "jkp" / "v0_factor_directions.csv").set_index("characteristic").direction
al = {"capx_gr": "capx_gr1"}
sd = V["CPZ, sus 500"].std()
Z = pd.DataFrame({k: J[al.get(b_, b_)] * dn[al.get(b_, b_)] for k, b_ in MAPA.items() if al.get(b_, b_) in J}).reindex(T.index)
ks = list(Z); print("características con factor JKP", len(ks))
C = pd.DataFrame({k: (v[ks] / v[ks].std()) @ (l0[[cc.index(z) for z in ks]] * sd[ks].values) for k, v in V.items()}); C["JKP"] = (Z / Z.std()) @ (l0[[cc.index(z) for z in ks]] * sd[ks].values)
print("compuesto, parecido con JKP", C.corr()["JKP"].round(2).to_dict())
OUT["compuesto_con_JKP"] = C.corr()["JKP"].to_dict()
OUT["ausentes_CPZ_por_sector"] = g.groupby("sec").en_CPZ.mean().to_dict()
u = json.loads((RES / "p52_auditoria.json").read_text()); u.update(OUT); (RES / "p52_auditoria.json").write_text(json.dumps(u, indent=1, ensure_ascii=False))
