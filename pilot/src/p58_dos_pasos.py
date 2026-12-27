"""Piloto · paso 58: ¿predecir y después optimizar, o aprender la cartera directamente? CPZ, 500 mayores, 26 características, neto de 10 pb.

Mismas empresas, características, neutralidad (mercado y beta), tope 1,5 %, exposición bruta <= 1 y costes que p51.
  LINEAL_OPT  PRINCIPAL: 1) ridge con freno hacia partes iguales (como p51) que predice el retorno relativo ajustado por volatilidad; 2) optimizador: max alfa'w - gamma/2 w'Sw - kappa·c·|w - w0| con los límites
  IGUAL_OPT   los 11 temas a partes iguales, con el mismo optimizador
  LINEAL_REG  la misma predicción con la regla de p49/p51 (sin correlaciones ni costes)
  DIRECTO     p51 COSTES, ya calculado (referencia)       IGUAL  partes iguales con la regla, ya calculado (referencia)
Se reestima cada enero con todo lo anterior desde 1967. Modelo de riesgo: se elige en 1977-1986 con señales al azar, sin mirar primas.
gamma y kappa (y theta en LINEAL_REG) se eligen una vez con el Sharpe neto de 1977-1986. Decisión: 1987-2011; reciente: 2004-2011. No se calcula 2012-2016.
Etapas: riesgo | humo_a | humo_b | mide. Preregistro: results/p58_preregistro.json."""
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
import numpy as np  # noqa: E402
import osqp  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import sparse as sp  # noqa: E402
import p51_pesos as c  # noqa: E402

c.Y1 = 2011
n, p28, RES = c.n, c.p28, c.RES
Y0, YD, Y1, COSTE, CAP = 1977, 1987, 2011, n.COSTE, n.CAP
GAMMAS, KAPPAS = (10., 30., 100.), (.25, .5, 1.)                          # kappa: coste repartido entre 4, 2 o 1 meses de tenencia
RIESGOS = ("DIAG", "PCA5", "PCA10", "CARACT", "CARACT_PCA5")
P = {"1987-2011": (1987, 2011), "1987-2003": (1987, 2003), "2004-2011": (2004, 2011)}
F_CFG = RES / "p58_config.json"
FRENO = .1                                                                # z de p51
S = {}


# ---------------------------------------------------------------- paso 1: predicción
def resid(G, x):
    return x - G @ np.linalg.lstsq(G, x, rcond=None)[0]


def prepara():
    """Por mes: características y retorno neutrales a mercado y beta en unidades de volatilidad; alfas; rentabilidades de las características."""
    L = n.D["L"]
    for q in L:
        ix = np.flatnonzero(q["inv"])
        s, G = q["vol"][ix], q["G"]["B0"][ix]
        Gs, X = G / s[:, None], q["X26"][ix]
        q["o"] = dict(ix=ix, col=q["col"][ix], s=s, G=G, X=resid(Gs, X - X.mean(0)), y=resid(Gs, q["r"][ix] / s), r=q["r"][ix])
        q["o"]["x"] = q["o"]["X"] @ c.S["lam0"]
        q["o"]["f"] = np.linalg.solve(q["o"]["X"].T @ q["o"]["X"] + 5 * np.eye(26), q["o"]["X"].T @ q["o"]["y"])
    XX, Xy = np.cumsum([q["o"]["X"].T @ q["o"]["X"] for q in L], 0), np.cumsum([q["o"]["X"].T @ q["o"]["y"] for q in L], 0)
    xx, xy = np.cumsum([q["o"]["x"] @ q["o"]["x"] for q in L]), np.cumsum([q["o"]["x"] @ q["o"]["y"] for q in L])
    N = np.cumsum([len(q["o"]["ix"]) for q in L])
    S["B"] = {}
    for a in range(Y0, Y1 + 1):
        T = sum(q["fecha"].year < a for q in L) - 1
        k = max(xy[T] / xx[T], 0.)
        S["B"][a] = np.linalg.solve(XX[T] + FRENO * N[T] * np.eye(26), Xy[T] + FRENO * N[T] * k * c.S["lam0"]), k      # mismo freno que p51: hacia partes iguales
    for q in L:
        if q["fecha"].year >= Y0:
            o, (b, k) = q["o"], S["B"][q["fecha"].year]
            o["alfa"] = {"LINEAL": o["s"] * (o["X"] @ b), "IGUAL": o["s"] * o["x"] * k}


# ---------------------------------------------------------------- riesgo
def riesgo(t, tipo):
    """(cargas B, varianza específica d) en unidades de rentabilidad mensual; solo meses anteriores a t."""
    L, o = n.D["L"], n.D["L"][t]["o"]
    ant = range(t - n.VENTANA, t)
    nivel2 = np.mean([np.mean(L[u]["o"]["y"] ** 2) for u in ant])
    B, d = np.zeros((len(o["ix"]), 0)), np.full(len(o["ix"]), nivel2)
    if "CARACT" in tipo:
        F = np.array([L[u]["o"]["f"] for u in ant])
        V = F.T @ F / len(F)
        V = .8 * V + .2 * np.trace(V) / 26 * np.eye(26)
        B = o["X"] @ np.linalg.cholesky(V)
        d = np.full(len(d), max(nivel2 - np.mean((B ** 2).sum(1)), .3 * nivel2))
    if "PCA" in tipo:
        K = int(tipo.split("PCA")[1])
        H = n.D["R"][t - n.VENTANA:t][:, o["col"]]
        H = H - np.nanmean(H, axis=1, keepdims=True)
        if "CARACT" in tipo:                                              # lo que no explican las características de hoy
            H = np.where(np.isfinite(H), H, 0.) - np.where(np.isfinite(H), 1., 0.) * (np.array([L[u]["o"]["f"] for u in ant]) @ o["X"].T * o["s"])
        H = np.where(np.isfinite(H), H, 0.) / o["s"]
        U, e, W = np.linalg.svd(H, full_matrices=False)
        g = np.sqrt(np.maximum(e[:K] ** 2 - e[K:].mean() ** 2, 0) / n.VENTANA)
        C = W[:K].T * g
        tope = np.sqrt(np.minimum(1., .7 * d / np.maximum((C ** 2).sum(1), 1e-12)))
        C = C * tope[:, None]
        B, d = np.hstack([B, C]), np.maximum(d - (C ** 2).sum(1), .3 * d)
    return B * o["s"][:, None], d * o["s"] ** 2


def evalua_riesgo(t):
    """Señales al azar: con alfa'w = 1, ¿qué modelo da menos varianza real? Sin primas."""
    o, g = n.D["L"][t]["o"], np.random.default_rng([7, t])
    A = resid(o["G"] / o["s"][:, None], g.normal(size=(len(o["ix"]), 200))) * o["s"][:, None]
    out = {}
    for tipo in RIESGOS:
        B, d = riesgo(t, tipo)
        inv = lambda M: M / d[:, None] - (B / d[:, None]) @ np.linalg.solve(np.eye(B.shape[1]) + B.T @ (B / d[:, None]), B.T @ (M / d[:, None]))  # noqa: E731,B023
        iA, iG = inv(A), inv(o["G"])
        W = iA - iG @ np.linalg.solve(o["G"].T @ iG, o["G"].T @ iA)
        W = W / (A * W).sum(0)
        prev = ((B.T @ W) ** 2).sum(0) + (d[:, None] * W ** 2).sum(0)
        out[tipo] = (o["r"] @ W) ** 2, prev
    return out


def etapa_riesgo():
    c.carga()
    prepara()
    ks = [t for t, q in enumerate(n.D["L"]) if Y0 <= q["fecha"].year < YD]
    with ProcessPoolExecutor(4, mp_context=get_context("fork")) as ex:
        R = list(ex.map(evalua_riesgo, ks))
    T = {k: {"varianza_real_relativa_a_DIAG": float(np.mean([r[k][0] for r in R]) / np.mean([r["DIAG"][0] for r in R])), "real/prevista": float(np.mean([(r[k][0] / r[k][1]).mean() for r in R]))} for k in RIESGOS}
    el = min(T, key=lambda k: T[k]["varianza_real_relativa_a_DIAG"])
    F_CFG.write_text(json.dumps({"riesgo": el, "tabla_1977_1986_senales_al_azar": T}, indent=1, ensure_ascii=False))
    print(pd.DataFrame(T).T.round(3).to_string(), "\nelegido", el)


# ---------------------------------------------------------------- paso 2: optimizador
def problema(alfa, B, d, G, w0, gamma, kc, cap=CAP):
    """max alfa'w - gamma/2 (|B'w|² + d w²) - kc |w - w0|, con G'w = 0, |w| <= cap, suma |w| <= 1. Variables: compras y ventas (w = w0 + b - v), f = B'w y a >= |w|.
    Escalado: w en unidades de 1/N."""
    N, K, e = len(alfa), B.shape[1], len(alfa)
    I, Z = sp.identity(N, format="csc"), None  # noqa: F841
    u = 1e4 / e                                                           # objetivo en unidades cómodas para el solver
    H = sp.block_diag([sp.diags(gamma * d / e * u), sp.csc_matrix((2 * N, 2 * N)), gamma / e * u * sp.identity(K)] if K else [sp.diags(gamma * d / e * u), sp.csc_matrix((2 * N, 2 * N))], format="csc")
    q = np.concatenate([-alfa * u, np.full(N, kc * u), np.zeros(N), np.zeros(K)])      # w, |dw|, |w|, f
    F0 = sp.csc_matrix((N, K))
    fil = [sp.hstack([sp.csc_matrix(G.T), sp.csc_matrix((G.shape[1], 2 * N + K))])]
    lo, hi = [np.zeros(G.shape[1])], [np.zeros(G.shape[1])]
    if K:
        fil.append(sp.hstack([sp.csc_matrix(B.T), sp.csc_matrix((K, 2 * N)), -sp.identity(K)]))
        lo.append(np.zeros(K)), hi.append(np.zeros(K))
    x0, inf = w0 * e, np.full(N, np.inf)
    fil += [sp.hstack([I, -I, 0 * I, F0]), sp.hstack([I, I, 0 * I, F0]), sp.hstack([I, 0 * I, -I, F0]), sp.hstack([I, 0 * I, I, F0]), sp.hstack([I, 0 * I, 0 * I, F0]), sp.csc_matrix(np.concatenate([np.zeros(2 * N), np.ones(N), np.zeros(K)])[None])]
    lo += [-inf, x0, -inf, np.zeros(N), np.full(N, -cap * e), [-np.inf]]
    hi += [x0, inf, np.zeros(N), inf, np.full(N, cap * e), [float(e)]]
    return H, q, sp.vstack(fil, format="csc"), np.concatenate(lo), np.concatenate(hi)


def optimiza(alfa, B, d, G, w0, gamma, kc):
    H, q, A, lo, hi = problema(alfa, B, d, G, w0, gamma, kc)
    m = osqp.OSQP()
    m.setup(sp.triu(H, format="csc"), q, A, lo, hi, verbose=False, eps_abs=1e-4, eps_rel=1e-4, max_iter=8000, polishing=False, rho=.1)
    r = m.solve()
    return r.x[:len(alfa)] / len(alfa), r.info


def simula(t):
    """Misma contabilidad que p49.simula; lo que sale de las 500 mayores se vende y paga coste."""
    sen, gamma, kap = t
    N = n.D["R"].shape[1]
    W, H, mal = np.zeros(N), [], 0
    for k, q in enumerate(n.D["L"]):
        if q["fecha"].year < Y0:
            continue
        o = q["o"]
        co = o["col"]
        w0 = W[co]
        w, inf = optimiza(o["alfa"][sen], *S["R"][k], o["G"], w0, gamma, kap * COSTE)
        mal += inf.status_val != 1
        w = np.where(np.abs(w - w0) < n.BANDA / 10, w0, w)
        w = w - o["G"] @ np.linalg.solve(o["G"].T @ o["G"], o["G"].T @ w)
        w /= max(np.abs(w).sum(), 1.)
        new, r = np.zeros(N), np.zeros(N)
        new[co], r[co] = w, o["r"]
        dw, bruto = np.abs(new - W).sum(), float(w @ o["r"])
        B, d = S["R"][k]
        H.append(dict(mes=q["mes"], bruto=bruto, coste=dw * COSTE, neto=bruto - dw * COSTE, rotacion=dw / 2, gross=np.abs(w).sum(), n=int((np.abs(w) > 1e-5).sum()), max_peso=np.abs(w).max(),
                      neutral=np.abs(o["G"].T @ w).max(), prevista=float(np.sum((B.T @ w) ** 2) + d @ w ** 2), mal=inf.status_val != 1))
        W = new * (1 + r) / (1 + bruto - dw * COSTE)
    return t, pd.DataFrame(H).set_index("mes")


def _riesgo(k):
    return k, riesgo(k, S["tipo"])


def reja():
    return [(s, g, k) for g in GAMMAS for k in KAPPAS for s in ("LINEAL", "IGUAL")]


def corre():
    S["tipo"] = json.loads(F_CFG.read_text())["riesgo"]
    n.BRAZOS["LINEAL_REG"] = (("B0", "LINEAL_REG"),)
    for q in n.D["L"]:
        if q["fecha"].year >= Y0:
            v = np.zeros(len(q["r"]))
            v[q["o"]["ix"]] = q["X26"][q["o"]["ix"]] @ S["B"][q["fecha"].year][0]
            q["s"] = {"LINEAL_REG": v}
    ks = [k for k, q in enumerate(n.D["L"]) if q["fecha"].year >= Y0]
    with ProcessPoolExecutor(4, mp_context=get_context("fork")) as ex:
        S["R"] = dict(ex.map(_riesgo, ks, chunksize=20))
    with ProcessPoolExecutor(4, mp_context=get_context("fork")) as ex:
        a = ex.map(simula, reja())
        b = list(ex.map(n.simula, [("LINEAL_REG", th) for th in c.THETAS]))
        return dict(a) | dict(b)


def resumen(H, ref):
    tr, sh = c.tramo, lambda x: p28.met(x)["sharpe"]
    dev = {t: sh(tr(h, Y0, YD - 1).neto) for t, h in H.items()}
    el = {v: max((t for t in H if t[0] == k), key=dev.get) for v, k in (("LINEAL_OPT", "LINEAL"), ("IGUAL_OPT", "IGUAL"), ("LINEAL_REG", "LINEAL_REG"))}
    D = {v: H[t] for v, t in el.items()}
    out = {"elegido_1977_1986": {v: list(t[1:]) for v, t in el.items()}, "sharpe_desarrollo": {"_".join(map(str, t)): x for t, x in dev.items()}}
    N = {v: h.neto for v, h in D.items()} | {k: ref[k] for k in ("DIRECTO", "IGUAL")}
    for v, x in N.items():
        out[v] = {k: sh(tr(x.to_frame("neto"), *z).neto) for k, z in P.items()}
        if v in D:
            h = tr(D[v], YD, Y1)
            out[v] |= {"detalle": p28.met(h.neto), "bruto": sh(h.bruto), "bruto 2004-2011": sh(tr(h, 2004, 2011).bruto), "coste_anual": float(h.coste.mean() * 12), "rotacion": float(h.rotacion.mean()), "gross": float(h.gross.mean())}
    for x, y in (("LINEAL_OPT", "DIRECTO"), ("LINEAL_OPT", "LINEAL_REG"), ("IGUAL_OPT", "IGUAL"), ("LINEAL_OPT", "IGUAL_OPT")):
        out[f"{x} - {y}"] = {}
        for k, z in P.items():
            p, q = tr(N[x].to_frame("neto"), *z).neto, tr(N[y].to_frame("neto"), *z).neto
            assert (p.index == q.index).all()
            o, pv, se = c.boot_dif(p.values, q.values)
            out[f"{x} - {y}"][k] = {"dif": o, "p": pv, "error": se, "corr": float(p.corr(q))}
    d, m = out["LINEAL_OPT - DIRECTO"], out["LINEAL_OPT"]
    f = {"gana a DIRECTO >= 0,10 en 1987-2011": d["1987-2011"]["dif"] >= .10, "con p < 0,05": d["1987-2011"]["p"] < .05, "gana a DIRECTO en 2004-2011": d["2004-2011"]["dif"] > 0, "gana a LINEAL_REG en 1987-2011": out["LINEAL_OPT - LINEAL_REG"]["1987-2011"]["dif"] > 0}
    out["filtro_metodo"] = {k: bool(v) for k, v in f.items()}
    out["dos_pasos_mejor"] = bool(all(f.values()))
    out["pasa_a_2012_2026"] = bool(out["dos_pasos_mejor"] and m["2004-2011"] >= .6)
    return out, D


# ---------------------------------------------------------------- comprobaciones
def humo_a():
    """Optimizador frente a otro solver, tiempos y señal plantada. Rentabilidades con signo al azar."""
    import clarabel
    t0 = time.time()
    c.carga(1)
    prepara()
    S["tipo"] = json.loads(F_CFG.read_text())["riesgo"]
    g, dif, tm, L = np.random.default_rng(2), [], [], n.D["L"]
    for k in (130, 250, 400, 530):
        o = L[k]["o"]
        B, d = riesgo(k, S["tipo"])
        w0 = resid(o["G"], g.normal(size=len(o["ix"])))
        w0 *= .8 / np.abs(w0).sum()
        for gam, kap in ((10., .25), (30., .5), (100., 1.)):
            a = o["alfa"]["LINEAL"]
            t1 = time.time()
            w, inf = optimiza(a, B, d, o["G"], w0, gam, kap * COSTE)
            tm.append(time.time() - t1)
            H, q, A, lo, hi = problema(a, B, d, o["G"], w0, gam, kap * COSTE)
            ig = lo == hi
            up, dn = ~ig & np.isfinite(hi), ~ig & np.isfinite(lo)
            M = sp.vstack([A[ig], A[up], -A[dn]], format="csc")
            st = clarabel.DefaultSettings()
            st.verbose = False
            z = np.array(clarabel.DefaultSolver(sp.triu(H, format="csc"), q, M, np.concatenate([hi[ig], hi[up], -lo[dn]]), [clarabel.ZeroConeT(int(ig.sum())), clarabel.NonnegativeConeT(int(up.sum() + dn.sum()))], st).solve().x)[:len(a)] / len(a)
            obj = lambda w: a @ w - gam / 2 * (np.sum((B.T @ w) ** 2) + d @ w ** 2) - kap * COSTE * np.abs(w - w0).sum()  # noqa: E731,B023
            w = resid(o["G"], w)
            dif.append((round((obj(z) - obj(w)) / abs(obj(z)), 5), round(float(np.abs(w - z).sum() / np.abs(z).sum()), 3), inf.iter, round(float(np.abs(w).sum()), 2)))
    print("frente a clarabel: (pérdida relativa de objetivo, diferencia de pesos, iteraciones, exposición)\n", dif, "\ns por problema", round(float(np.mean(tm)), 3))
    b0 = S["B"][1995][0].copy()
    for q in L:
        if q["fecha"].year >= 1995:
            q["r"] = g.normal(0, .1, len(q["r"]))
    n.vols()
    prepara()
    print("información futura, dif. máx.", float(np.abs(S["B"][1995][0] - b0).max()), "| s", round(time.time() - t0))


def humo_b():
    """Ejecución completa con signo de cada mes al azar."""
    t0 = time.time()
    c.carga(1)
    prepara()
    H = corre()
    ref = pd.DataFrame({"DIRECTO": H[("LINEAL_REG", .5)].neto, "IGUAL": H[("LINEAL_REG", 1.)].neto})      # solo ocupa el sitio
    out, D = resumen(H, ref)
    for v, h in D.items():
        h = c.tramo(h, YD, Y1)
        print(f"{v:11s}{out['elegido_1977_1986'][v]} rot {h.rotacion.mean():.3f} gross {h.gross.mean():.2f} n {h.n.mean():.0f} máx {h.max_peso.max():.4f} | placebo bruto {p28.met(h.bruto)['sharpe']:.2f} vol {h.bruto.std() * 12 ** .5:.4f}"
              + (f" | neutral {h.neutral.max():.0e} real/prevista {(h.bruto ** 2).mean() / h.prevista.mean():.2f} sin converger {h.mal.mean():.3f}" if "neutral" in h else ""))
    print("todas:", {str(t): (round(h.rotacion.mean(), 2), round(h.gross.mean(), 2), int(h.n.mean())) for t, h in H.items()})
    print("errores", {k: {t: round(v[t]["error"], 2) for t in P} for k, v in out.items() if " - " in k}, "| s", round(time.time() - t0))


def mide():
    pre = json.loads((RES / "p58_preregistro.json").read_text())
    for f, h in pre["codigo"].items():
        assert hashlib.sha256((RES.parent / f).read_bytes()).hexdigest() == h, f"cambió {f}"
    assert not (RES / "p58_resultado.json").exists(), "p58 es una única ejecución"
    c.carga()
    prepara()
    H = corre()
    ref = pd.DataFrame({"DIRECTO": pd.read_csv(RES / "p54_series.csv", index_col=0)["L_0"], "IGUAL": pd.read_csv(RES / "p51_series.csv", index_col=0)["IGUAL"]})
    ref.index = pd.PeriodIndex(ref.index, freq="M")
    out, D = resumen(H, ref)
    out["LINEAL_OPT"]["real/prevista"] = float((c.tramo(D["LINEAL_OPT"], YD, Y1).bruto ** 2).mean() / c.tramo(D["LINEAL_OPT"], YD, Y1).prevista.mean())
    out["sin_converger"] = {v: float(h.mal.mean()) for v, h in D.items() if "mal" in h}
    pd.DataFrame({v: h.neto for v, h in D.items()} | {k: ref[k] for k in ref}).dropna().to_csv(RES / "p58_series.csv")
    (RES / "p58_resultado.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float))
    print(json.dumps(out, indent=1, ensure_ascii=False, default=float))


if __name__ == "__main__":
    {"riesgo": etapa_riesgo, "humo_a": humo_a, "humo_b": humo_b, "mide": mide}[sys.argv[1]]()
