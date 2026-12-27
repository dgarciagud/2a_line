"""Piloto · paso 51: aprender directamente los pesos de la cartera (idea MSRR de Kelly-Xiu y Cramer y otros; costes dentro del objetivo, como Wang, Harvey y otros).

Versión lineal. La puntuación de cada acción es X·lam, con X = 26 características en rangos gaussianos y lam = un peso por característica.
La cartera objetivo es K·lam: neutral a mercado y beta, ajustada por volatilidad, y acercándose una fracción theta cada mes. Por eso su rentabilidad es lineal en lam y se puede
maximizar   media(R) - var(R)/2 - z/2 · s · |lam - k·lam0|²,   que da la dirección de máximo Sharpe. El problema es cóncavo: solución única, sin azar.
Versiones (mismos datos, neutralidad, tope, banda y costes; solo cambia lam):
  IGUAL   lam0: los 11 temas de p32 a igual peso, signos fijados de antemano
  PESOS   lam aprendido con R sin costes
  COSTES  PRINCIPAL: lam aprendido con R neta de 10 pb por dólar negociado
lam se reestima cada enero con todo lo anterior desde 1967, solo con las 500 mayores. z (freno hacia lam0) y theta se eligen una vez por versión con 1977-1986.
Decisión: 1987-2016; tramo reciente: 2004-2016. Etapas: humo | mide. Preregistro: results/p51_preregistro.json.
"""
import hashlib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p49_residual as n  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

m, p28, RES, boot_dif, alfa = n.m, n.p28, n.RES, n.boot_dif, n.alfa
Y0, YD, Y1 = 1977, 1987, 2016
THETAS, ZS = (.25, .5, 1.), (.01, .1, 1., 10.)
VERS = ("IGUAL", "PESOS", "COSTES")
TEMAS = {t: {c: s for c, s in d.items() if c in n.C26} for t, d in m.TEMAS_A.items()}
assert sorted(c for d in TEMAS.values() for c in d) == sorted(n.C26)
TR = {"1977-1986": (1977, 1986), "1987-2003": (1987, 2003), "2004-2016": (2004, 2016)}
S = {}


# ---------------------------------------------------------------- datos
def carga(signos=None):
    """signos: semilla para multiplicar cada mes por +1 o -1 al azar; conserva el riesgo y las correlaciones y borra las primas."""
    n.Y1 = Y1
    n.carga()
    L = n.D["L"]
    n.vols()
    g = np.random.default_rng([n.SEED, signos or 0])
    for q in L:
        q["G"] = {"B0": np.column_stack([np.ones(len(q["r"])), q["b"]])}
        q["X26"] = q["X"][:, n.D["usa"]["26"]].astype(float)
        if signos is not None:
            q["r"] = (q["r"] - q["r"].mean()) * g.choice([-1., 1.])
    # lam0: cada tema, media de sus características con signo, dividida por su desviación media anterior a 1977
    l0 = np.zeros(26)
    for d in TEMAS.values():
        j, s = [n.C26.index(c) for c in d], np.array(list(d.values()), float) / len(d)
        l0[j] = s / np.mean([(q["X26"][q["inv"]][:, j] @ s).std() for q in L if q["fecha"].year < Y0])
    S["lam0"] = l0 / len(TEMAS)


def matriz(q):
    """Pesos objetivo por unidad de cada característica en las 500 mayores (misma cuenta que p49.objetivo)."""
    ix = np.flatnonzero(q["inv"])
    s, X = q["vol"][ix], q["X26"][ix]
    Gs, X = q["G"]["B0"][ix] / s[:, None], X - X.mean(0)
    return ix, (X - Gs @ np.linalg.lstsq(Gs, X, rcond=None)[0]) / s[:, None] / len(ix)


def acumula(theta):
    """F: rentabilidad mensual de la cartera seguida con ritmo theta, por característica. DK: operaciones de cada mes, por característica."""
    N, L = n.D["R"].shape[1], n.D["L"]
    K, F, DK, fin = np.zeros((N, 26)), [], [], [0]
    for t, q in enumerate(L):
        ix, M = matriz(q)
        c, act = q["col"][ix], np.zeros(N, bool)
        act[c] = True
        nue = np.zeros((N, 26))
        nue[c] = M if t == 0 else theta * M + (1 - theta) * K[c]
        F.append(nue[c].T @ q["r"][ix])
        d = nue - K
        DK.append(d[act | (np.abs(K).sum(1) > 0)].astype("float32"))
        fin.append(fin[-1] + len(DK[-1]))
        K = nue
    return np.array(F), np.vstack(DK), np.array(fin)


# ---------------------------------------------------------------- aprendizaje
def aprende(F, DK, fin, z, c, detalle=False):
    """lam óptimo. c = coste por dólar negociado dentro del objetivo (0 = PESOS, con solución exacta)."""
    T, mu, V = len(F), F.mean(0), np.cov(F.T, bias=True)
    l0, s = S["lam0"], np.trace(V) / 26
    A = V + z * s * np.eye(26)
    cm = lambda l: c * np.abs(DK @ l.astype("float32")).sum() / T  # noqa: E731
    k_b = max(mu @ l0, 1e-6) / (l0 @ V @ l0)
    k = max(mu @ l0 - (cm(l0) if c else 0.), 0.) / (l0 @ V @ l0)
    if not c:
        return np.linalg.solve(A, mu + z * s * k * l0)
    fila = np.repeat(np.arange(T), np.diff(fin))
    eps = 1e-3 * np.abs(DK @ (k_b * l0).astype("float32")).mean()
    Lc = np.linalg.cholesky(A)

    def f(u):
        l = np.linalg.solve(Lc.T, u)
        d = DK @ l.astype("float32")
        a = np.sqrt(d.astype(float) ** 2 + eps ** 2)
        cost = c * np.bincount(fila, a - eps, T)
        R = F @ l - cost
        dc = R - R.mean()
        w = (1 - dc) / T                                             # derivada de media - var/2 respecto a R_t
        gr = F.T @ w - c * (DK.T @ (w[fila] * d / a).astype("float32")).astype(float) - z * s * (l - k * l0)
        val = R.mean() - (dc @ dc) / T / 2 - z * s * ((l - k * l0) @ (l - k * l0)) / 2
        return -val, -np.linalg.solve(Lc, gr)

    o = minimize(f, Lc.T @ np.linalg.solve(A, np.maximum(mu @ l0, 0) / (l0 @ V @ l0) * z * s * l0 + mu) * .5, jac=True, method="L-BFGS-B", options=dict(maxiter=400, ftol=1e-12, gtol=1e-7))
    l = np.linalg.solve(Lc.T, o.x)
    return (l, o, f, Lc) if detalle else l


def camino(t):
    """lam de cada año para (versión, theta, z)."""
    v, th, z = t
    F, DK, fin = S["K"][th]
    out = {}
    for a in range(Y0, Y1 + 1):
        T = S["meses"][a]
        out[a] = S["lam0"] if v == "IGUAL" else aprende(F[:T], DK[:fin[T]], fin[:T + 1], z, n.COSTE if v == "COSTES" else 0.)
    return t, out


def reja():
    return [("IGUAL", th, 0.) for th in THETAS] + [(v, th, z) for v in ("COSTES", "PESOS") for th in THETAS for z in ZS]


def _sim(t):
    nom = f"{t[0]}_{t[1]}_{t[2]}"
    n.BRAZOS[nom] = (("B0", nom),)
    for q in n.D["L"]:
        if q["fecha"].year >= Y0:
            q["s"] = {nom: q["X26"] @ S["LAM"][t][q["fecha"].year]}
    return t, n.simula((nom, t[1]))[1]


def corre():
    with ProcessPoolExecutor(3, mp_context=get_context("fork")) as ex:
        S["K"] = dict(zip(THETAS, ex.map(acumula, THETAS)))
    S["meses"] = {a: sum(q["fecha"].year < a for q in n.D["L"]) for a in range(Y0, Y1 + 1)}
    with ProcessPoolExecutor(4, mp_context=get_context("fork")) as ex:
        S["LAM"] = dict(ex.map(camino, reja()))
    with ProcessPoolExecutor(4, mp_context=get_context("fork")) as ex:
        return dict(ex.map(_sim, reja()))


def tramo(h, a, z):
    return h[(h.index.year >= a) & (h.index.year <= z)]


def resumen(H):
    dev = {t: p28.met(tramo(h, Y0, YD - 1).neto)["sharpe"] for t, h in H.items()}
    eleg = {v: max((t for t in H if t[0] == v), key=dev.get) for v in VERS}
    D = {v: tramo(H[eleg[v]], YD, Y1) for v in VERS}
    out = {"elegido_con_1977_1986": {v: {"theta": t[1], "z": t[2]} for v, t in eleg.items()}, "sharpe_neto_desarrollo": {"_".join(map(str, t)): x for t, x in dev.items()}}
    for v, h in D.items():
        e = {"neto": p28.met(h.neto), "sin_costes": p28.met(h.bruto), "coste_anual": float(h.coste.mean() * 12), "rotacion": float(h.rotacion.mean()), "valores": float(h.n.mean()), "max_peso": float(h.max_peso.max())}
        e |= {f"neto {k}": p28.met(tramo(H[eleg[v]], a, z).neto)["sharpe"] for k, (a, z) in TR.items()}
        out[v] = e
    for a, b in (("COSTES", "IGUAL"), ("PESOS", "IGUAL"), ("COSTES", "PESOS")):
        o, pv, se = boot_dif(D[a].neto.values, D[b].neto.values)
        r = {v: tramo(D[v], 2004, 2016).neto.values for v in (a, b)}
        o2, pv2, se2 = boot_dif(r[a], r[b])
        out[f"{a} - {b}"] = {"dif": o, "p": pv, "error": se, "corr": float(D[a].neto.corr(D[b].neto)), "dif 2004-2016": o2, "p 2004-2016": pv2, "error 2004-2016": se2} | alfa(D[a].neto.values, D[b].neto.values)
    d, c = out["COSTES - IGUAL"], out["COSTES"]
    f = {"mejora sobre IGUAL >= 0,15": d["dif"] >= .15, "p < 0,05": d["p"] < .05, "mejora > 0 en 2004-2016": d["dif 2004-2016"] > 0, "Sharpe neto >= 0,60 en 2004-2016": c["neto 2004-2016"] >= .6}
    out["filtro"], out["pasa"] = {k: bool(x) for k, x in f.items()}, bool(all(f.values()))
    return out, eleg


# ---------------------------------------------------------------- etapas
def humo():
    t0 = time.time()
    carga(1)
    H = corre()
    print("rejilla completa", round(time.time() - t0), "s")
    out, el = resumen(H)
    for v in VERS:
        h = tramo(H[el[v]], YD, Y1)
        print(f"{v:7s}{el[v][1:]} meses {len(h)} rot {h.rotacion.mean():.3f} coste {h.coste.mean() * 12:.4f} gross {h.gross.mean():.3f} n {h.n.mean():.0f} máx {h.max_peso.max():.4f} neto {h.neto_mercado.max():.0e} "
              f"beta {h.beta.max():.0e} | placebo: Sharpe bruto {p28.met(h.bruto)['sharpe']:.2f} vol {h.bruto.std() * 12 ** .5:.3f}")
    print("error de la diferencia", {k: (round(out[k]["error"], 2), "2004-16", round(out[k]["error 2004-2016"], 2)) for k in out if " - " in k})
    for z in ZS:
        print("rotación media con theta 0,5 y z", z, {v: round(float(H[(v, .5, z)].rotacion.mean()), 3) for v in ("PESOS", "COSTES")})
    # solución: derivada correcta, punto óptimo y límites
    F, DK, fin = S["K"][.5]
    T = S["meses"][1990]
    a = (F[:T], DK[:fin[T]], fin[:T + 1])
    l, o, f, Lc = aprende(*a, .1, n.COSTE, True)
    from scipy.optimize import approx_fprime
    u = o.x * 1.3
    ga = f(u)[1]
    print("derivada, error relativo", round(float(np.abs(approx_fprime(u, lambda x: f(x)[0], 1e-3 * np.abs(u).mean()) - ga).max() / np.abs(ga).max()), 4), "| converge", o.success, o.nit)
    g = np.random.default_rng(3)
    print("otro punto de partida, dif. relativa", round(float(np.abs(minimize(f, g.normal(0, np.abs(o.x).mean(), 26), jac=True, method="L-BFGS-B", options=dict(maxiter=800, ftol=1e-13, gtol=1e-8)).x - o.x).max() / np.abs(o.x).max()), 4))
    cs = lambda x, y: float(x @ y / np.linalg.norm(x) / np.linalg.norm(y))  # noqa: E731
    F2 = F[:T] + 2 * np.abs(F[:T] @ S["lam0"]).mean() / (S["lam0"] @ S["lam0"]) * S["lam0"]                  # con prima positiva, un freno enorme debe devolver IGUAL
    print("z enorme: parecido con IGUAL", [round(cs(aprende(F2, a[1], a[2], 1e6, c), S["lam0"]), 4) for c in (0., n.COSTE)], "| coste 0 iterativo = exacto", round(cs(aprende(*a, .1, 1e-12), aprende(*a, .1, 0.)), 5))
    # señal plantada: la misma prima en una característica lenta (BEME) y en una rápida (ST_REV)
    jl, jr = n.C26.index("BEME"), n.C26.index("ST_REV")
    for q in n.D["L"]:
        q["r0"] = q["r"].copy()
        q["r"] = q["r"] + .0015 * q["X26"][:, jl] - .0015 * q["X26"][:, jr]
    F, DK, fin = acumula(1.)
    for v, c in (("PESOS", 0.), ("COSTES", n.COSTE)):
        l = aprende(F, DK, fin, .1, c)
        r = np.argsort(-np.abs(l))[:3]
        print("señal plantada", v, "mayores pesos", [(n.C26[j], round(float(l[j] / np.abs(l).sum()), 2)) for j in r], "| rápida / lenta", round(float(-l[jr] / l[jl]), 2))
    # sin información futura
    for q in n.D["L"]:
        q["r"] = q["r0"]
    viejo = {a: aprende(*[S["K"][.5][0][:S["meses"][a]], S["K"][.5][1][:S["K"][.5][2][S["meses"][a]]], S["K"][.5][2][:S["meses"][a] + 1]], .1, n.COSTE) for a in (1995,)}
    for q in n.D["L"]:
        if q["fecha"].year >= 1995:
            q["r"] = g.normal(0, .1, len(q["r"]))
    n.vols()
    F, DK, fin = acumula(.5)
    T = S["meses"][1995]
    print("información futura, dif. máx.", float(np.abs(aprende(F[:T], DK[:fin[T]], fin[:T + 1], .1, n.COSTE) - viejo[1995]).max()), "| s", round(time.time() - t0))


def mide():
    pre = json.loads((RES / "p51_preregistro.json").read_text())
    for f, h in pre["codigo"].items():
        assert hashlib.sha256((RES.parent / f).read_bytes()).hexdigest() == h, f"cambió {f}"
    assert not (RES / "p51_resultado.json").exists(), "p51 es una única ejecución"
    carga()
    H = corre()
    out, el = resumen(H)
    tema = {c: t for t, d in TEMAS.items() for c in d}
    for v in VERS:
        l = pd.DataFrame(S["LAM"][el[v]], index=n.C26)
        l = l / l.abs().sum()
        out[v]["peso_absoluto_por_tema"] = {str(a): l[a].abs().groupby(tema).sum().round(3).to_dict() for a in (1987, 2004, 2016)}
        out[v]["pesos_2016"] = l[2016].round(3).to_dict()
    pd.DataFrame({v: H[el[v]].neto for v in VERS}).to_csv(RES / "p51_series.csv")
    (RES / "p51_resultado.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float))
    print(json.dumps(out, indent=1, ensure_ascii=False, default=float))


if __name__ == "__main__":
    {"humo": humo, "mide": mide}[sys.argv[1]]()
