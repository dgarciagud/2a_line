"""Piloto · paso 54: aprender la cartera a varias velocidades y con árboles (CPZ). Extiende p51; mismos datos, neutralidad, tope, banda, costes y theta 0,5.

  REF      p51 COSTES tal cual (z 0,1; theta 0,5; toda la historia pesa igual)
  VELOC    tres copias de REF con memoria de semivida 36 meses, 120 meses e infinita. Se mezclan cada enero con pesos exp(Sharpe neto de sus últimos 60 meses reales
           fuera de muestra) / suma; a partes iguales mientras haya menos de 24 meses
  ARBOLES  PRINCIPAL: cada copia lineal continúa con árboles de profundidad 3 que maximizan el mismo objetivo (media - var/2 de la cartera neta, con seguimiento theta y costes):
           cada árbol se ajusta al gradiente del objetivo respecto a la puntuación de cada acción y entra con el 3 % de su paso óptimo. Misma mezcla de velocidades
Todo se reestima cada enero con datos anteriores. Único ajuste elegido: número de árboles (10, 30 o 100), con el Sharpe neto de 1977-1986. Sin azar.
Decisión: 1987-2016; tramo reciente: 2004-2016. Etapas: humo | mide. Preregistro: results/p54_preregistro.json.
"""
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

for v_ in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v_] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import minimize  # noqa: E402
import p51_pesos as c  # noqa: E402

n, p28, RES = c.n, c.p28, c.RES
Y0, YD, Y1, THETA, Z, COSTE = c.Y0, c.YD, c.Y1, .5, .1, c.n.COSTE
SEMI = (36, 120, 0)                          # 0 = toda la historia por igual
JS, NU = (10, 30, 100), .03
LGB = dict(num_leaves=8, max_depth=3, min_data_in_leaf=200, min_sum_hessian_in_leaf=2000, lambda_l2=0., learning_rate=1., max_bin=63, num_threads=1, verbosity=-1,
           deterministic=True, force_row_wise=True, boost_from_average=False)
S = {}


def omega(T, h):
    w = np.ones(T) if not h else .5 ** (np.arange(T)[::-1] / h)
    return w / w.sum()


# ---------------------------------------------------------------- lineal con olvido
def aprende(F, DK, fin, w, z=Z, cst=COSTE):
    """Como p51.aprende, con peso w por mes."""
    T, l0 = len(F), c.S["lam0"]
    mu = w @ F
    V = (F - mu).T @ ((F - mu) * w[:, None])
    s, fila = np.trace(V) / 26, np.repeat(np.arange(T), np.diff(fin))
    A = V + z * s * np.eye(26)
    d0 = np.abs(DK @ l0.astype("float32"))
    k = max(mu @ l0 - cst * w @ np.bincount(fila, d0, T), 0.) / (l0 @ V @ l0)
    eps = 1e-3 * np.abs(DK @ (max(mu @ l0, 1e-6) / (l0 @ V @ l0) * l0).astype("float32")).mean()
    Lc = np.linalg.cholesky(A)

    def f(u):
        l = np.linalg.solve(Lc.T, u)
        d = DK @ l.astype("float32")
        a = np.sqrt(d.astype(float) ** 2 + eps ** 2)
        R = F @ l - cst * np.bincount(fila, a - eps, T)
        rm = w @ R
        e = w * (1 - (R - rm))
        g = F.T @ e - cst * (DK.T @ (e[fila] * d / a).astype("float32")).astype(float) - z * s * (l - k * l0)
        return -(rm - w @ (R - rm) ** 2 / 2 - z * s * ((l - k * l0) @ (l - k * l0)) / 2), -np.linalg.solve(Lc, g)

    o = minimize(f, Lc.T @ np.linalg.solve(A, mu) * .5, jac=True, method="L-BFGS-B", options=dict(maxiter=400, ftol=1e-12, gtol=1e-7))
    return np.linalg.solve(Lc.T, o.x)


# ---------------------------------------------------------------- cartera como función lineal de la puntuación
def prepara():
    """Matrices de las 500 mayores de cada mes, con columnas compactas."""
    L = n.D["L"]
    usa = np.unique(np.concatenate([q["col"][q["inv"]] for q in L]))
    B = dict(ini=[0], col=[], Q=[], is_=[], X=[], r=[], n=len(usa))
    for q in L:
        ix = np.flatnonzero(q["inv"])
        s = q["vol"][ix]
        B["Q"].append(np.linalg.qr(q["G"]["B0"][ix] / s[:, None])[0])
        B["col"].append(np.searchsorted(usa, q["col"][ix]))
        B["is_"].append(1 / s / len(ix))
        B["X"].append(q["X26"][ix])
        B["r"].append(q["r"][ix])
        B["ini"].append(B["ini"][-1] + len(ix))
    B["X"] = np.vstack(B["X"])
    S["B"] = B


def cartera(f, T):
    """Puntuación por fila -> pesos seguidos K (T x empresas), operaciones DK y rentabilidad bruta R. Lineal en f."""
    B = S["B"]
    K, DK, R, ant = np.zeros((T, B["n"])), np.zeros((T, B["n"])), np.zeros(T), np.zeros(B["n"])
    for t in range(T):
        x = f[B["ini"][t]:B["ini"][t + 1]]
        x = x - x.mean()
        w = (x - B["Q"][t] @ (B["Q"][t].T @ x)) * B["is_"][t]
        co = B["col"][t]
        K[t, co] = w if t == 0 else THETA * w + (1 - THETA) * ant[co]
        R[t] = K[t, co] @ B["r"][t]
        DK[t] = K[t] - ant
        ant = K[t]
    return K, DK, R


def objetivo(DK, R, w, eps, grad=True):
    a = np.sqrt(DK ** 2 + eps ** 2)
    N = R - COSTE * (a - eps).sum(1)
    m = w @ N
    v = m - w @ (N - m) ** 2 / 2
    if not grad:
        return v
    B, T = S["B"], len(R)
    e = w * (1 - (N - m))
    sg = COSTE * DK / a * e[:, None]
    g, lam = np.empty(B["ini"][T]), np.zeros(B["n"])
    for t in range(T - 1, -1, -1):
        co = B["col"][t]
        nu = -sg[t]
        if t + 1 < T:
            nu = nu + sg[t + 1]
            s_ = B["col"][t + 1]
            nu[s_] += (1 - THETA) * lam[s_]
        nu[co] += e[t] * B["r"][t]
        y = nu[co] * (1. if t == 0 else THETA) * B["is_"][t]
        y = y - B["Q"][t] @ (B["Q"][t].T @ y)
        g[B["ini"][t]:B["ini"][t + 1]] = y - y.mean()
        # lo que no pertenece al universo este mes no se conserva: su peso es cero y no transmite gradiente
        lam = nu
    return v, g


def paso(DK, R, dDK, dR, w, eps):
    """Paso óptimo en la dirección del árbol: tres iteraciones de Newton en una dimensión."""
    x = 0.
    for _ in range(3):
        D = DK + x * dDK
        a = np.sqrt(D ** 2 + eps ** 2)
        N = R + x * dR - COSTE * (a - eps).sum(1)
        d1 = dR - COSTE * (D * dDK / a).sum(1)
        m = w @ N
        g = w @ d1 - w @ ((N - m) * (d1 - w @ d1))
        hh = w @ (d1 - w @ d1) ** 2 + COSTE * w @ (dDK ** 2 * eps ** 2 / a ** 3).sum(1)
        x += g / max(hh, 1e-18)
    return max(x, 0.)


def arboles(T, lam, w, J=max(JS), traza=False):
    """Árboles que continúan la solución lineal X·lam. Devuelve [(booster, pasos)]."""
    B = S["B"]
    X = B["X"][:B["ini"][T]]
    f = X @ lam
    _, DK, R = cartera(f, T)
    eps = 1e-2 * np.abs(DK).sum() / np.count_nonzero(DK)
    peso = np.repeat(w / w.max(), np.diff(B["ini"][:T + 1]))
    ds = lgb.Dataset(X, label=np.zeros(len(X)), params=LGB, free_raw_data=False).construct()
    E = dict(ant=np.zeros(len(X)), pasos=[], v=[])
    est = [DK, R]

    def fobj(pred, _):
        arbol = pred - E["ant"]
        E["ant"] = pred.copy()
        if len(E["v"]):                                                  # incorpora el árbol recién ajustado
            _, dDK, dR = cartera(arbol, T)
            x = NU * paso(est[0], est[1], dDK, dR, w, eps)
            E["pasos"].append(x)
            est[0], est[1] = est[0] + x * dDK, est[1] + x * dR
        v, g = objetivo(est[0], est[1], w, eps)
        E["v"].append(v)
        return -g / g.std(), peso                                       # escala libre: el tamaño lo fija el paso óptimo
    b = lgb.Booster(dict(LGB, objective="none"), ds)
    for _ in range(J):
        if b.update(fobj=fobj):
            break
    fobj(b.predict(X, raw_score=True) if b.num_trees() else np.zeros(len(X)), None)
    P = E["pasos"] + [0.] * (J - len(E["pasos"]))
    return (b, np.array(P), E["v"]) if traza else (b, np.array(P))


def puntua(b, pasos, X):
    """Suma acumulada de los árboles en cada corte de JS."""
    hoja = b.predict(X, pred_leaf=True).reshape(len(X), -1)
    V = np.column_stack([np.array([b.get_leaf_output(j, i) for i in range(hoja[:, j].max() + 1)])[hoja[:, j]] * pasos[j] for j in range(hoja.shape[1])]) if hoja.shape[1] else np.zeros((len(X), 1))
    return {J: V[:, :J].sum(1) for J in JS}


def anio(t):
    h, a = t
    F, DK, fin = S["K"]
    T = S["meses"][a]
    w = omega(T, h)
    lam = aprende(F[:T], DK[:fin[T]], fin[:T + 1], w)
    b, P = arboles(T, lam, w)
    B, T2 = S["B"], S["meses"].get(a + 1, len(n.D["L"]))
    X = B["X"][B["ini"][T]:B["ini"][T2]]
    lin = X @ lam
    return t, lam, {("L", h): lin, **{(J, h): lin + v for J, v in puntua(b, P, X).items()}}


# ---------------------------------------------------------------- carteras
def pon(nom, sc):
    """sc: puntuación por fila de las 500 mayores (desde Y0)."""
    n.BRAZOS[nom] = (("B0", nom),)
    B = S["B"]
    for t in range(S["meses"][Y0], len(n.D["L"])):
        q = n.D["L"][t]
        v = np.zeros(len(q["r"]))
        v[q["inv"]] = sc[B["ini"][t]:B["ini"][t + 1]]
        q.setdefault("s", {})[nom] = v


def _sim(nom):
    return nom, n.simula((nom, THETA))[1]


def simula(noms):
    with ProcessPoolExecutor(4, mp_context=get_context("fork")) as ex:
        return dict(ex.map(_sim, noms))


def mezcla(tipo, H):
    """Puntuación mezclada de las tres velocidades; pesos de cada enero con resultados anteriores."""
    B, out, pi = S["B"], np.zeros(S["B"]["ini"][-1]), {}
    N = pd.DataFrame({h: H[f"{tipo}_{h}"].neto for h in SEMI})
    for a in range(Y0, Y1 + 1):
        z = N[N.index.year < a].iloc[-60:]
        p = np.ones(3) if len(z) < 24 else np.exp((z.mean() / z.std() * 12 ** .5).values)
        pi[a] = p / p.sum()
        for t in range(S["meses"][a], S["meses"].get(a + 1, len(n.D["L"]))):
            s = slice(B["ini"][t], B["ini"][t + 1])
            for h, k in zip(SEMI, pi[a]):
                v = S["SC"][(tipo, h)][s]
                out[s] += k * (v - v.mean()) / max(v.std(), 1e-12)
    return out, pi


def corre():
    S["K"] = c.acumula(THETA)
    S["meses"] = {a: sum(q["fecha"].year < a for q in n.D["L"]) for a in range(Y0, Y1 + 1)}
    prepara()
    B = S["B"]
    S["SC"], S["LAM"] = {(k, h): np.zeros(B["ini"][-1]) for k in ("L",) + JS for h in SEMI}, {}
    with ProcessPoolExecutor(4, mp_context=get_context("fork")) as ex:
        for (h, a), lam, d in ex.map(anio, sorted(((h, a) for h in SEMI for a in range(Y0, Y1 + 1)), key=lambda t: -t[1])):
            S["LAM"][(h, a)] = lam
            s = slice(B["ini"][S["meses"][a]], B["ini"][S["meses"].get(a + 1, len(n.D["L"]))])
            for k, v in d.items():
                S["SC"][k][s] = v
    for (k, h), v in S["SC"].items():
        pon(f"{k}_{h}", v)
    pon("IGUAL", B["X"] @ c.S["lam0"])
    H = simula([f"{k}_{h}" for k, h in S["SC"]] + ["IGUAL"])
    PI = {}
    for k in ("L",) + JS:
        sc, PI[k] = mezcla(k, H)
        pon(f"{k}_mix", sc)
    H |= simula([f"{k}_mix" for k in ("L",) + JS])
    return H, PI


def resumen(H):
    tr, sh = c.tramo, lambda h: p28.met(h.neto)["sharpe"]
    dev = {k: sh(tr(H[k], Y0, YD - 1)) for k in H}
    J = max(JS, key=lambda j: dev[f"{j}_mix"])
    N = {"REF": "L_0", "VELOC": "L_mix", "ARBOLES": f"{J}_mix"}
    out = {"arboles_elegidos": J, "sharpe_desarrollo": dev}
    D = {v: tr(H[k], YD, Y1) for v, k in N.items()}
    for v, h in D.items():
        out[v] = {"neto": p28.met(h.neto), "sin_costes": p28.met(h.bruto), "rotacion": float(h.rotacion.mean()), "max_peso": float(h.max_peso.max()),
                  **{f"neto {k}": sh(tr(h, a, z)) for k, (a, z) in {"1987-2003": (1987, 2003), "2004-2016": (2004, 2016)}.items()}}
    for a, b in (("ARBOLES", "REF"), ("VELOC", "REF"), ("ARBOLES", "VELOC")):
        r = {}
        for k, (y, z) in {"1987-2016": (YD, Y1), "2004-2016": (2004, 2016)}.items():
            o, pv, se = c.boot_dif(tr(D[a], y, z).neto.values, tr(D[b], y, z).neto.values)
            r[k] = {"dif": o, "p": pv, "error": se}
        out[f"{a} - {b}"] = r | {"corr": float(D[a].neto.corr(D[b].neto))}
    out["componentes"] = {k: {"1987-2016": sh(tr(H[k], YD, Y1)), "2004-2016": sh(tr(H[k], 2004, 2016)), "rotacion": float(tr(H[k], YD, Y1).rotacion.mean())}
                          for k in [f"{t}_{h}" for t in ("L", J) for h in SEMI]}
    d = out["ARBOLES - REF"]
    f = {"Sharpe neto >= 0,60 en 2004-2016": out["ARBOLES"]["neto 2004-2016"] >= .6, "mejora sobre REF >= 0,10 en 2004-2016": d["2004-2016"]["dif"] >= .10,
         "mejora sobre REF > 0 con p < 0,025 en 1987-2016": d["1987-2016"]["dif"] > 0 and d["1987-2016"]["p"] < .025, "no peor que VELOC en 1987-2016": out["ARBOLES - VELOC"]["1987-2016"]["dif"] >= 0}
    out["filtro"], out["pasa"] = {k: bool(x) for k, x in f.items()}, bool(all(f.values()))
    return out


# ---------------------------------------------------------------- comprobaciones
def humo_a():
    """Piezas sueltas, con rentabilidades de signo al azar."""
    t0 = time.time()
    c.carga(1)
    S["K"] = c.acumula(THETA)
    S["meses"] = {a: sum(q["fecha"].year < a for q in n.D["L"]) for a in range(Y0, Y1 + 1)}
    prepara()
    B, (F, DK, fin) = S["B"], S["K"]
    g = np.random.default_rng(5)
    T = S["meses"][1980]
    l = aprende(F[:T], DK[:fin[T]], fin[:T + 1], omega(T, 0))
    l51 = c.aprende(F[:T], DK[:fin[T]], fin[:T + 1], Z, COSTE)
    print("sin olvido = p51, dif. relativa", float(np.abs(l - l51).max() / np.abs(l51).max()))
    f = B["X"][:B["ini"][T]] @ l
    _, dk, R = cartera(f, T)
    print("cartera por puntuación = por característica", float(np.abs(R - F[:T] @ l).max()), float(np.abs(np.abs(dk).sum() - np.abs(DK[:fin[T]] @ l).sum())))
    w, eps = omega(T, 36), 1e-2 * np.abs(dk).sum() / np.count_nonzero(dk)
    v, gr = objetivo(dk, R, w, eps)
    u = g.normal(size=len(f)) * np.abs(f).mean()
    h = 1e-3
    q = [objetivo(*cartera(f + s * h * u, T)[1:], w, eps, False) for s in (1, -1)]
    print("gradiente: numérico / analítico", (q[0] - q[1]) / (2 * h) / (gr @ u))
    t1 = time.time()
    b, P, V = arboles(T, l, w, traza=True)
    print("árboles", b.num_trees(), "objetivo sube siempre", bool((np.diff(V) >= -1e-12).all()), [round(V[k] * 1e3, 3) for k in (0, 10, 30, len(V) - 1)], "| s por ajuste", round(time.time() - t1, 1), "meses", T)
    J = puntua(b, P, B["X"][:B["ini"][T]])[100]
    _, dk2, R2 = cartera(f + J, T)
    print("predicción reproduce el entrenamiento, dif.", abs(objetivo(dk2, R2, w, eps, False) - V[-1]))
    print("s", round(time.time() - t0))


def humo_b():
    """Señales plantadas: interacción y cambio de signo."""
    c.carga(1)
    jb, jp, jm = n.C26.index("BEME"), n.C26.index("PROF"), n.C26.index("r12_2")
    for q in n.D["L"]:
        X = q["X26"]
        q["r"] = q["r"] + .002 * np.sign(X[:, jb]) * np.sign(X[:, jp]) + .002 * X[:, jm] * (1 if q["fecha"].year < 1974 else -1)
    n.vols()
    S["K"] = c.acumula(THETA)
    S["meses"] = {a: sum(q["fecha"].year < a for q in n.D["L"]) for a in range(Y0, Y1 + 1)}
    prepara()
    B = S["B"]
    for h in SEMI:
        _, lam, d = anio((h, 1980))
        T, T2 = S["meses"][1980], S["meses"][1981]
        X = B["X"][B["ini"][T]:B["ini"][T2]]
        inter = np.sign(X[:, jb]) * np.sign(X[:, jp])
        print("semivida", h, "| peso de la señal que cambió de signo en 1974", round(float(lam[jm] / np.abs(lam).sum()), 3),
              "| parecido con la interacción: lineal", round(np.corrcoef(d[("L", h)], inter)[0, 1], 2), {J: round(np.corrcoef(d[(J, h)] - d[("L", h)], inter)[0, 1], 2) for J in JS})
    # sin información futura
    ref = {h: anio((h, 1980))[2] for h in SEMI}
    g = np.random.default_rng(9)
    for q in n.D["L"][S["meses"][1980]:]:
        q["r"] = g.normal(0, .1, len(q["r"]))
    n.vols()
    S["K"] = c.acumula(THETA)
    prepara()
    print("información futura, dif. máx.", max(float(np.abs(anio((h, 1980))[2][(J, h)] - ref[h][(J, h)]).max()) for h in SEMI for J in ("L",) + JS))


def humo_c():
    """Ejecución completa con signo de cada mes al azar."""
    t0 = time.time()
    c.carga(1)
    H, PI = corre()
    out = resumen(H)
    for k in ("L_0", "L_mix") + tuple(f"{j}_mix" for j in JS):
        h = c.tramo(H[k], YD, Y1)
        if k != "L_mix" and k != "L_0":
            print("   correlación con VELOC", round(h.neto.corr(c.tramo(H["L_mix"], YD, Y1).neto), 3))
        print(f"{k:8s} meses {len(h)} rot {h.rotacion.mean():.3f} gross {h.gross.mean():.3f} máx {h.max_peso.max():.4f} neutral {h.neto_mercado.max():.0e} {h.beta.max():.0e} | placebo Sharpe bruto {p28.met(h.bruto)['sharpe']:.2f}")
    print("errores de la diferencia", {k: {t: round(v[t]["error"], 2) for t in ("1987-2016", "2004-2016")} for k, v in out.items() if " - " in k})
    print("pesos de velocidad 1977, 1990, 2010", [PI["L"][a].round(2).tolist() for a in (1977, 1990, 2010)], "| filtro en placebo", out["pasa"], "| s", round(time.time() - t0))


def mide():
    pre = json.loads((RES / "p54_preregistro.json").read_text())
    for f, h in pre["codigo"].items():
        assert hashlib.sha256((RES.parent / f).read_bytes()).hexdigest() == h, f"cambió {f}"
    assert not (RES / "p54_resultado.json").exists(), "p54 es una única ejecución"
    c.carga()
    H, PI = corre()
    out = resumen(H)
    v = pd.read_csv(RES / "p51_series.csv", index_col=0)["COSTES"].values
    out["REF_reproduce_p51"] = float(np.abs(H["L_0"].neto.values - v).max())
    out["pesos_velocidad"] = {str(a): {"VELOC": PI["L"][a].round(3).tolist(), "ARBOLES": PI[out["arboles_elegidos"]][a].round(3).tolist()} for a in range(Y0, Y1 + 1)}
    pd.DataFrame({k: h.neto for k, h in H.items()}).to_csv(RES / "p54_series.csv")
    (RES / "p54_resultado.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float))
    print(json.dumps({k: x for k, x in out.items() if k != "pesos_velocidad"}, indent=1, ensure_ascii=False, default=float))


if __name__ == "__main__":
    {"humo_a": humo_a, "humo_b": humo_b, "humo_c": humo_c, "mide": mide}[sys.argv[1]]()
