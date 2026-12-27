"""p69 · descomposición POSTERIOR al resultado, a petición del usuario; descriptiva, no decide. 800 empresas: predictor (partes iguales / LightGBM) x cartera (regla de p67 / optimizador / optimizador sin costes / optimizador sin modelo de riesgo común)."""
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import p69_escalera as p
import numpy as np, pandas as pd
n, b, a, RES = p.n, p.b, p.a, p.RES
p.GR.pop("500")
a.carga(); p.monta()
with ProcessPoolExecutor(4, mp_context=get_context("fork")) as ex:
    for t, o, _ in ex.map(p.predice, [("800", "M4", y) for y in range(p.Y1, p.Y0 - 1, -1)]):
        p.PRE.setdefault(("800", "M4"), {}).update({k: x / x.std() for k, x in o.items()})
b.prepara = p.prepara
riesgo = b.d2.riesgo
def corre(t):
    m, c = t
    if c == "regla":
        for k, q in enumerate(n.D["L"]):
            if k in p.PRE[("800", m)]:
                z = np.zeros(len(q["col"])); z[q["O"]["800"]["ix"]] = p.PRE[("800", m)][k]; q["s"] = {"x": z}
        return t, a.simula("AMPLIA")[1]
    if c == "opt sin costes": b.KAPPA = 0.
    if c == "opt sin riesgo comun":                                       # mismo riesgo total de cada acción, sin correlaciones
        def f(k, _):
            B, d = riesgo(k, "CARACT"); return B * 0, d + (B ** 2).sum(1)
        b.d2.riesgo = f
    v = f"800_{m}"; b.OPT[v] = (v, True)
    return t, b.simula(v)[1]
C = ("regla", "opt sin costes", "opt sin riesgo comun", "opt")
import multiprocessing as mp
with mp.get_context("fork").Pool(4, maxtasksperchild=1) as po:
    H = dict(po.map(corre, [(m, c) for c in C for m in ("M4", "M0")], chunksize=1))
s = pd.read_csv(RES / "p69_series.csv", header=[0, 1], index_col=0); s = s[s.index.notna()].astype(float); s.index = pd.PeriodIndex(s.index, freq="M")
for k, v in ((("M4", "opt"), "800_M4"), (("M0", "opt"), "800_M0"), (("M0", "regla"), "AMPLIA")): print("reproduce", v, float((H[k].neto - s[(v, "neto")]).abs().max()))
sh = lambda x: p.p28.met(x)["sharpe"]
D = {k: p.tramo(h, 1987, 2011) for k, h in H.items()}
R = pd.DataFrame({k: {f"neto {t}": sh(p.tramo(h, *z).neto) for t, z in p.P.items()} | {f"bruto {t}": sh(p.tramo(h, *z).bruto) for t, z in p.P.items()} | {"rot": h.rotacion.mean(), "coste": h.coste.mean() * 12, "rent bruta": h.bruto.mean() * 12, "vol": h.neto.std() * 12 ** .5, "gross": h.gross.mean()} for k, h in D.items()}).T
print(R.round(3).to_string())
for c in ("neto", "bruto"):
    for t, z in p.P.items():
        S = {k: sh(p.tramo(h, *z)[c]) for k, h in D.items()}
        A, L, O, F = S[("M0", "regla")], S[("M4", "regla")], S[("M0", "opt")], S[("M4", "opt")]
        print(c, t, f"base {A:.2f} | LightGBM {L - A:+.2f} con regla, {F - O:+.2f} con opt, media {(L - A + F - O) / 2:+.2f} | opt {O - A:+.2f} con iguales, {F - L:+.2f} con LightGBM, media {(O - A + F - L) / 2:+.2f} | interacción {F - L - O + A:+.2f} | total {F:.2f}")
for x, y in ((("M4", "regla"), ("M0", "regla")), (("M4", "opt"), ("M0", "opt")), (("M0", "opt"), ("M0", "regla")), (("M4", "opt"), ("M4", "regla"))):
    print(x, "-", y, {t: tuple(round(float(e), 2) for e in p.boot_dif(p.tramo(D[x], *z).neto.values, p.tramo(D[y], *z).neto.values)) for t, z in p.P.items()})
R.to_csv(RES / "p69_descomposicion.csv")
