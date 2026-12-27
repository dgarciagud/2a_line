"""p70 · calibraciones ANTES del plan, solo con CPZ 2004-2011 (ya visto): (a) modelo congelado frente a reentrenado; (b) sesgo de usar solo empresas que siguen vivas al final. No usa 2012-2026.
La lista de Darwinex es de hoy, así que (b) imita: 800 más negociadas que además cotizan en diciembre de 2011."""
import sys
from multiprocessing import get_context
import p69_escalera as p
import numpy as np, pandas as pd
n, b, a, RES = p.n, p.b, p.a, p.RES
p.GR.pop("500")
a.carga()
L = n.D["L"]
viva = set(L[-1]["col"])
for q in L:                                                               # solo cambia la cartera desde julio de 2005 (77 meses hasta diciembre de 2011 son 6,4 años, como 2020-2026)
    q["U"]["VIVAS"] = q["U"]["AMPLIA"] & (np.isin(q["col"], list(viva)) if q["fecha"] >= pd.Timestamp("2005-07-01") else True)
p.monta()
ctx = get_context("fork")
with ctx.Pool(4) as po:
    for (g, m, y), o, _ in po.imap_unordered(p.predice, [("800", "M4", y) for y in range(p.Y1, p.Y0 - 1, -1)]):
        p.PRE.setdefault((g, "M4"), {}).update({k: x / x.std() for k, x in o.items()})
import lightgbm as lgb
tr = [q["O"]["800"] for q in L if q["fecha"].year < 2001]                 # congelado: 3,5 años antes de empezar y 10 al acabar, como 2016 frente a 2020-2026
w = np.concatenate([np.full(len(o["y"]), 1000 / len(o["y"]), "float32") for o in tr])
f = lgb.train(n.LGB | {"num_threads": 4}, lgb.Dataset(np.vstack([o["F"] for o in tr]), np.concatenate([o["y"] for o in tr]).astype("float32"), weight=w), n.ARBOLES)
p.PRE[("800", "FIJO")] = dict(p.PRE[("800", "M4")])
for k, q in enumerate(L):
    if q["fecha"].year >= 2001:
        o = q["O"]["800"]; z = f.predict(o["F"]); x = p.resid(o["G"] / o["s"][:, None], z - z.mean()); p.PRE[("800", "FIJO")][k] = x / x.std()
c = [np.corrcoef(p.PRE[("800", "FIJO")][k], p.PRE[("800", "M4")][k])[0, 1] for k, q in enumerate(L) if q["fecha"] >= pd.Timestamp("2004-07-01")]
print("parecido congelado-reentrenado", round(np.mean(c), 3), round(c[0], 3), round(c[-1], 3))
b.prepara = p.prepara
def corre(t):
    m, vivas = t
    if vivas:                                                             # mismo modelo y mismas puntuaciones; las que no llegan vivas a 2011 no se pueden comprar
        for k, q in enumerate(L):
            o = q["O"]["800"]; s = q["U"]["VIVAS"][o["ix"]]
            if not s.all():
                for g in ("ix", "col", "s", "G", "r", "c", "F", "x"): o[g] = o[g][s]
                Gs = o["G"] / o["s"][:, None]; X = q["X26"][o["ix"]]; o["X"], o["y"] = p.resid(Gs, X - X.mean(0)), p.resid(Gs, o["r"] / o["s"])
                for mm in ("M0", "M4", "FIJO"): z = p.PRE[("800", mm)][k][s]; p.PRE[("800", mm)][k] = p.resid(Gs, z - z.mean())
    v = f"800_{m}"; b.OPT[v] = (v, True)
    return t, b.simula(v)[1]
with ctx.Pool(4, maxtasksperchild=1) as po:
    H = dict(po.map(corre, [("M4", 0), ("M4", 1), ("FIJO", 0), ("FIJO", 1), ("M0", 0), ("M0", 1)], chunksize=1))
sh = lambda x: round(float(p.p28.met(x)["sharpe"]), 2)
T = {"2004-07..2011": ("2004-07", "2011-12"), "2005-08..2011": ("2005-08", "2011-12")}
print(pd.DataFrame({f"{m}{' vivas' if v else ''}": {k: sh(h.neto[slice(*t)]) for k, t in T.items()} for (m, v), h in H.items()}).T.to_string())
for x, y in ((("M4", 1), ("M4", 0)), (("FIJO", 1), ("FIJO", 0)), (("M0", 1), ("M0", 0)), (("FIJO", 0), ("M4", 0))):
    d, pv, se = p.boot_dif(H[x].neto["2005-08":].values, H[y].neto["2005-08":].values); print(x, "-", y, round(d, 2), "error", round(se, 2))
print("empresas vivas", [int(q["U"]["VIVAS"].sum()) for q in L[-77::12]])
