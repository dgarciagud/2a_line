"""p69 · revisión POSTERIOR al resultado, no preregistrada y sin poder de decisión: ¿de dónde sale el Sharpe de LightGBM en las 800?"""
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import p69_escalera as p
import lightgbm as lgb, numpy as np, pandas as pd
n, b, RES = p.n, p.b, p.RES
p.GR.pop("500")
jr = n.C26.index("ST_REV")
USA = {"M4": list(range(26)), "M4SR": [j for j in range(26) if j != jr]}
def ajusta(t):
    m, y = t; L = n.D["L"]; u = USA[m]
    tr = [q["O"]["800"] for q in L if q["fecha"].year < y]
    f = lgb.train(n.LGB, lgb.Dataset(np.vstack([o["F"][:, u] for o in tr]), np.concatenate([o["y"] for o in tr]).astype("float32"), weight=np.concatenate([np.full(len(o["y"]), 1000 / len(o["y"]), "float32") for o in tr])), n.ARBOLES)
    out = {}
    for k, q in enumerate(L):
        if q["fecha"].year == y:
            o = q["O"]["800"]; z = f.predict(o["F"][:, u]); x = p.resid(o["G"] / o["s"][:, None], z - z.mean()); out[k] = x / x.std()
    g = np.zeros(26); g[u] = f.feature_importance("gain"); return t, out, g / g.sum()
p.a.carga(); p.monta()
imp = {}
with ProcessPoolExecutor(4, mp_context=get_context("fork")) as ex:
    for (m, y), o, g in ex.map(ajusta, [(m, y) for y in range(2011, 1976, -1) for m in USA]):
        p.PRE.setdefault(("800", m), {}).update(o)
        if m == "M4": imp[y] = g
L = n.D["L"]; q = L[400]; l = np.linalg.lstsq(q["X26"], q["s"]["x"], rcond=None)[0]; l[jr] = 0
p.PRE[("800", "M0SR")] = {}
for k, q in enumerate(L):
    if q["fecha"].year >= 1977:
        o = q["O"]["800"]; z = q["X26"][o["ix"]] @ l; x = p.resid(o["G"] / o["s"][:, None], z - z.mean()); p.PRE[("800", "M0SR")][k] = x / x.std()
b.prepara = p.prepara
V = ("800_M4", "800_M4SR", "800_M0SR"); b.OPT.update({v: (v, True) for v in V})
with ProcessPoolExecutor(3, mp_context=get_context("fork")) as ex: H = dict(ex.map(b.simula, V))
s = pd.read_csv(RES / "p69_series.csv", header=[0, 1], index_col=0); s = s[s.index.notna()].astype(float); s.index = pd.PeriodIndex(s.index, freq="M")
print("reproduce", float((H["800_M4"].neto - s[("800_M4", "neto")]).abs().max()))
sh = lambda x: round(float(x.mean() / x.std() * 12 ** .5), 2); T = {"87-11": ("1987-01", "2011-12"), "87-03": ("1987-01", "2003-12"), "04-11": ("2004-01", "2011-12"), "04-07": ("2004-01", "2007-12"), "08-11": ("2008-01", "2011-12")}
H["800_M0"] = pd.DataFrame({"neto": s[("800_M0", "neto")], "bruto": s[("800_M0", "bruto")]}); H["800_M0"]["coste"] = H["800_M0"].bruto - H["800_M0"].neto
for v, h in H.items():
    print(v, {k: sh(h.neto[slice(*t)]) for k, t in T.items()}, "coste x2", {k: sh((h.bruto - 2 * h.coste)[slice(*t)]) for k, t in T.items() if k in ("87-11", "04-11")}, "x3", sh((h.bruto - 3 * h.coste)["2004-01":]), "rot", round(h.rotacion["1987-01":].mean(), 2) if "rotacion" in h else "")
y = pd.DataFrame({v: h.neto["1987-01":] for v, h in H.items()}); print((y.groupby(y.index.year).sum() * 100).round(1).T.to_string())
x = y["800_M4"]["2004-01":]; print("04-11 sin los 5 mejores meses", sh(x.drop(x.nlargest(5).index)), "mejores", x.nlargest(5).round(3).to_dict(), "peor", x.nsmallest(3).round(3).to_dict())
D = RES.parent / "data/raw/p60"
def ff(f):
    t = [r.split(",") for r in (D / f).read_text(errors="replace").splitlines()]; i = next(i for i, r in enumerate(t) if len(r) > 1 and r[0].strip() == "" and r[1].strip()); r = [z for z in t[i + 1:] if len(z[0].strip()) == 6 and z[0].strip().isdigit()]
    d = pd.DataFrame([[float(c) / 100 for c in z[1:]] for z in r], index=pd.PeriodIndex([z[0].strip() for z in r], freq="M"), columns=[c.strip() for c in t[i][1:]]); return d[~d.index.duplicated()]
F = pd.concat([ff("F-F_Research_Data_5_Factors_2x3.csv").drop(columns="RF"), ff("F-F_Momentum_Factor.csv"), ff("F-F_ST_Reversal_Factor.csv")], axis=1)
def alfa(z, X):
    X = X.loc[z.index]; A = np.column_stack([np.ones(len(z)), X.values]); c = np.linalg.lstsq(A, z.values, rcond=None)[0]; u = A * (z.values - A @ c)[:, None]; S = u.T @ u
    for j in range(1, 7): G = u[j:].T @ u[:-j]; S += (1 - j / 7) * (G + G.T)
    I = np.linalg.inv(A.T @ A); return round(c[0] * 1200, 2), round(c[0] / (I @ S @ I)[0, 0] ** .5, 1), dict(zip(X.columns, c[1:].round(2)))
for v in ("800_M4", "800_M4SR", "800_M0"):
    for k in ("87-11", "04-11"): print("alfa %/año, t:", v, k, alfa(H[v].neto[slice(*T[k])], F))
I = pd.DataFrame(imp, index=n.C26).T
print("importancia", (I.loc[1987:2003].mean().sort_values(ascending=False).head(8) * 100).round(0).to_dict(), (I.loc[2004:].mean().sort_values(ascending=False).head(8) * 100).round(0).to_dict())
pd.concat({v: H[v][["bruto", "neto", "coste"]] for v in H}, axis=1).to_csv(RES / "p69_revision_series.csv")
