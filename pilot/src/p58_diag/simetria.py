"""Diagnóstico de p58 con rentabilidades de signo al azar y prima plantada: ¿parte la regresión en desventaja por no tener el freno hacia partes iguales? Nada real."""
import sys; sys.path.insert(0, 'src')
import p58_dos_pasos as d, numpy as np
c, n = d.c, d.n
seed, caso = int(sys.argv[1]), sys.argv[2]
c.carga(seed)
g = np.random.default_rng(100 + seed)
v = c.S["lam0"] * 1. if caso == "a_favor" else g.permutation(c.S["lam0"]) * g.choice([-1, 1], 26)   # prima según partes iguales, o repartida al azar
v = v / np.linalg.norm(v) * .0014
for q in n.D["L"]: q["r"] = q["r"] + q["X26"] @ v
n.vols(); d.prepara()
F, DK, fin = c.acumula(.5); L = n.D["L"]
M = {a: sum(q["fecha"].year < a for q in L) for a in range(1977, 2012)}
lam = {a: c.aprende(F[:T], DK[:fin[T]], fin[:T + 1], .1, n.COSTE) for a, T in M.items()}
XX, Xy = np.cumsum([q["o"]["X"].T @ q["o"]["X"] for q in L], 0), np.cumsum([q["o"]["X"].T @ q["o"]["y"] for q in L], 0); N = np.cumsum([len(q["o"]["ix"]) for q in L])
fr = {a: np.linalg.solve(XX[T-1] + .1*N[T-1]*np.eye(26), Xy[T-1] + .1*N[T-1]*d.S["B"][a][1]*c.S["lam0"]) for a, T in M.items()}
n.BRAZOS |= {k: (("B0", k),) for k in ("DIR", "REG", "REGF")}
ks = [k for k, q in enumerate(L) if q["fecha"].year >= 1977]
d.S["R"] = {k: d.riesgo(k, "CARACT") for k in ks}
for k in ks:
    q = L[k]; a = q["fecha"].year; q["s"] = {"DIR": q["X26"] @ lam[a], "REG": q["X26"] @ d.S["B"][a][0], "REGF": q["X26"] @ fr[a]}
    q["o"]["alfa"]["FRENO"] = q["o"]["s"] * (q["o"]["X"] @ fr[a])
sh = lambda h: round(d.p28.met(c.tramo(h, 1987, 2011).neto)["sharpe"], 2)
print(seed, caso, {k: sh(n.simula((k, .5))[1]) for k in ("DIR", "REG", "REGF")} | {k + "_OPT": sh(d.simula((k, 10., 1.))[1]) for k in ("LINEAL", "FRENO")}, flush=True)
