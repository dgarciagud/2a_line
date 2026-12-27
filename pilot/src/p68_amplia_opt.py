"""Piloto · paso 68: las 800 más negociadas (p67) con los 11 temas a partes iguales y el optimizador de p58. CPZ, 1987-2011.

Optimizador (cada mes):  max alfa'w - gamma/2 · w'Sw - kappa · suma_i c_i |w_i - w0_i|
  alfa   puntuación a partes iguales x volatilidad x k; k = pendiente estimada cada enero con todo lo anterior, en el mismo grupo de empresas
  S      modelo de riesgo por características elegido en p58 (CARACT)
  c_i    coste por dólar negociado de CADA acción: 10 pb en las 500 mayores, 20 pb en el resto; w0 = lo que ya se tiene, tras la deriva del mes
  kappa  0,25: el coste se paga una vez y la posición dura varios meses. gamma = 30. Los dos, los que ya eligió p58 para IGUAL_OPT con 1977-1986; aquí no se elige nada
  límites: neutral a mercado y beta, 1,5 % por acción, exposición bruta <= 1
Lo que sale del grupo se vende. La rentabilidad neta resta el coste ENTERO (kappa = 1) de cada operación, también de las ventas obligadas.
  AMPLIA_OPT  PRINCIPAL      IGUAL_OPT  las 500 mayores con el mismo optimizador (referencia)      AMPLIA, IGUAL  regla de p67
  PLANO_OPT   descriptiva: como AMPLIA_OPT, pero el optimizador cree que todas cuestan 10 pb (paga lo mismo que las demás)
Se simula desde enero de 1986 para llegar a 1987 con la cartera formada. Etapas: solver | humo [semilla] | mide. Preregistro: results/p68_preregistro.json."""
import hashlib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p58_dos_pasos as d2  # noqa: E402  (fija un hilo por proceso)
import p67_amplia as a  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

n, p28, RES, boot_dif, tramo, resid = a.n, a.p28, a.RES, a.boot_dif, a.tramo, d2.resid
GAMMA, KAPPA, INI = 30., .25, 1986
YD, Y1 = 1987, 2011
OPT = {"AMPLIA_OPT": ("AMPLIA", True), "IGUAL_OPT": ("IGUAL", True), "PLANO_OPT": ("AMPLIA", False)}
P = {"1987-2011": (1987, 2011), "1987-2003": (1987, 2003), "2004-2011": (2004, 2011)}


def prepara(g):
    """p58.prepara para el grupo g, con la puntuación a partes iguales."""
    L, xx, xy = n.D["L"], [], []
    for q in L:
        ix = np.flatnonzero(q["U"][g])
        s, G = q["vol"][ix], q["G"]["B0"][ix]
        Gs, X = G / s[:, None], q["X26"][ix]
        o = q["o"] = dict(ix=ix, col=q["col"][ix], s=s, G=G, X=resid(Gs, X - X.mean(0)), y=resid(Gs, q["r"][ix] / s), r=q["r"][ix], c=q["c"][ix])
        z = q["s"]["x"][ix]
        o["x"] = resid(Gs, z - z.mean())
        o["f"] = np.linalg.solve(o["X"].T @ o["X"] + 5 * np.eye(26), o["X"].T @ o["y"])
        xx.append(o["x"] @ o["x"]), xy.append(o["x"] @ o["y"])
    xx, xy, an = np.cumsum(xx), np.cumsum(xy), np.array([q["fecha"].year for q in L])
    ks = {}
    for y in range(INI, Y1 + 1):
        T = (an < y).sum() - 1
        ks[y] = max(xy[T] / xx[T], 0.)
    for q in L:
        if q["fecha"].year >= INI:
            q["o"]["alfa"] = q["o"]["s"] * q["o"]["x"] * ks[q["fecha"].year]
    return ks


def simula(v):
    g, propio = OPT[v]
    prepara(g)
    N = n.D["R"].shape[1]
    W, H, cu, t0 = np.zeros(N), [], np.full(N, a.CARO), time.time()
    for k, q in enumerate(n.D["L"]):
        if q["fecha"].year < INI:
            continue
        o = q["o"]
        co = o["col"]
        w0 = W[co]
        B, d = d2.riesgo(k, "CARACT")
        w, inf = d2.optimiza(o["alfa"], B, d, o["G"], w0, GAMMA, KAPPA * (o["c"] if propio else n.COSTE))
        w = np.where(np.abs(w - w0) < n.BANDA / 10, w0, w)
        w = w - o["G"] @ np.linalg.solve(o["G"].T @ o["G"], o["G"].T @ w)
        w /= max(np.abs(w).sum(), 1.)
        new, r = np.zeros(N), np.zeros(N)
        new[co], r[co] = w, o["r"]
        cu[q["col"]] = q["c"]
        fuera = np.ones(N, bool)
        fuera[co] = False
        dw = np.abs(new - W)
        bruto, coste = float(w @ o["r"]), float(dw @ cu)
        H.append(dict(mes=q["mes"], bruto=bruto, neto=bruto - coste, coste=coste, rotacion=dw.sum() / 2, obligada=np.abs(W[fuera]).sum() / 2, gross=np.abs(w).sum(), n=int((np.abs(w) > 1e-5).sum()), max_peso=np.abs(w).max(),
                      neutral=np.abs(o["G"].T @ w).max(), prevista=float(np.sum((B.T @ w) ** 2) + d @ w ** 2), mal=inf.status_val != 1, caras=float(np.abs(w[o["c"] > n.COSTE]).sum()), rot_caras=float(dw[cu > n.COSTE].sum() / 2)))
        W = new * (1 + r) / (1 + bruto - coste)
    return v, pd.DataFrame(H).set_index("mes")


def corre():
    with ProcessPoolExecutor(4, mp_context=get_context("fork")) as ex:
        o, r = ex.map(simula, OPT), ex.map(a.simula, ("AMPLIA", "IGUAL"))
        return dict(o) | dict(r)


def resumen(H):
    D = {v: tramo(h, YD, Y1) for v, h in H.items()}
    sh = lambda x: p28.met(x)["sharpe"]  # noqa: E731
    out = {v: {k: sh(tramo(h, *z).neto) for k, z in P.items()} | {"detalle": p28.met(h.neto), "bruto": sh(h.bruto), "bruto 2004-2011": sh(tramo(h, 2004, 2011).bruto), "coste_anual": float(h.coste.mean() * 12), "rotacion": float(h.rotacion.mean()), "gross": float(h.gross.mean())} for v, h in D.items()}
    for x, y in (("AMPLIA_OPT", "IGUAL_OPT"), ("AMPLIA_OPT", "AMPLIA"), ("AMPLIA_OPT", "PLANO_OPT"), ("IGUAL_OPT", "IGUAL"), ("AMPLIA_OPT", "IGUAL")):
        out[f"{x} - {y}"] = {}
        for k, z in P.items():
            p, q = tramo(D[x], *z).neto, tramo(D[y], *z).neto
            assert (p.index == q.index).all()
            o, pv, se = boot_dif(p.values, q.values)
            out[f"{x} - {y}"][k] = {"dif": o, "p": pv, "error": se, "corr": float(p.corr(q))}
    e, m = out["AMPLIA_OPT - IGUAL_OPT"], out["AMPLIA_OPT"]
    f = {"más empresas: mejora >= 0,10 sobre IGUAL_OPT en 1987-2011": e["1987-2011"]["dif"] >= .1, "más empresas: mejora > 0 en 2004-2011": e["2004-2011"]["dif"] > 0,
         "optimizador: gana a AMPLIA en 2004-2011": out["AMPLIA_OPT - AMPLIA"]["2004-2011"]["dif"] > 0, "Sharpe neto >= 0,60 en 2004-2011": m["2004-2011"] >= .6}
    out["filtro"], out["pasa"] = {k: bool(x) for k, x in f.items()}, bool(all(f.values()))
    return out, D


# ---------------------------------------------------------------- comprobaciones
def planta(prima, nuevas=1.):
    """Prima conocida por unidad de puntuación (en unidades de volatilidad) sobre rentabilidades con signo al azar."""
    for q in n.D["L"]:
        q["r"] = q["r"] + prima * q["vol"] * (q["s"]["x"] - q["s"]["x"].mean()) / q["s"]["x"].std() * np.where(q["U"]["IGUAL"], 1., nuevas)


def solver():
    """Frente a otro solver con 800 empresas y costes distintos; persistencia de la puntuación; información futura."""
    import clarabel
    from scipy import sparse as sp
    a.carga(1)
    planta(.0025)
    n.vols()
    k1 = prepara("AMPLIA")
    L, g, dif, tm = n.D["L"], np.random.default_rng(2), [], []
    for k in (260, 400, 530):
        o = L[k]["o"]
        B, d = d2.riesgo(k, "CARACT")
        w0 = resid(o["G"], g.normal(size=len(o["ix"])))
        w0 *= .8 / np.abs(w0).sum()
        t1, kc = time.time(), KAPPA * o["c"]
        w, inf = d2.optimiza(o["alfa"], B, d, o["G"], w0, GAMMA, kc)
        tm.append(time.time() - t1)
        H, q, A, lo, hi = d2.problema(o["alfa"], B, d, o["G"], w0, GAMMA, kc)
        ig = lo == hi
        up, dn = ~ig & np.isfinite(hi), ~ig & np.isfinite(lo)
        st = clarabel.DefaultSettings()
        st.verbose = False
        z = np.array(clarabel.DefaultSolver(sp.triu(H, format="csc"), q, sp.vstack([A[ig], A[up], -A[dn]], format="csc"), np.concatenate([hi[ig], hi[up], -lo[dn]]), [clarabel.ZeroConeT(int(ig.sum())), clarabel.NonnegativeConeT(int(up.sum() + dn.sum()))], st).solve().x)[:len(w)] / len(w)
        obj = lambda x: o["alfa"] @ x - GAMMA / 2 * (np.sum((B.T @ x) ** 2) + d @ x ** 2) - (kc * np.abs(x - w0)).sum()  # noqa: E731,B023
        dif.append((round((obj(z) - obj(resid(o["G"], w))) / abs(obj(z)), 5), round(float(np.abs(w - z).sum() / np.abs(z).sum()), 4), inf.iter))
    print("frente a clarabel (pérdida de objetivo, dif. de pesos, iteraciones)", dif, "s/problema", round(np.mean(tm), 3))
    N, ac = n.D["R"].shape[1], {h: [] for h in (1, 3, 6, 12)}
    V = np.full((len(L), N), np.nan)
    for k, q in enumerate(L):
        V[k, q["o"]["col"]] = q["o"]["x"]
    for h in ac:
        for k in range(240, len(L) - h):
            m = np.isfinite(V[k]) & np.isfinite(V[k + h])
            ac[h].append(np.corrcoef(V[k, m], V[k + h, m])[0, 1])
    print("persistencia de la puntuación a 1, 3, 6 y 12 meses", {h: round(float(np.mean(x)), 2) for h, x in ac.items()})
    for q in L:
        if q["fecha"].year >= 1995:
            q["r"] = g.normal(0, .1, len(q["r"]))
    n.vols()
    print("información futura, dif. k 1995:", abs(prepara("AMPLIA")[1995] - k1[1995]))


def humo(sem=1, prima=.0025, nuevas=1.):
    t0 = time.time()
    a.carga(int(sem))
    planta(float(prima), float(nuevas))
    H = corre()
    out, D = resumen(H)
    for v, h in D.items():
        print(f"{v:10s} rot {h.rotacion.mean():.3f} gross {h.gross.mean():.2f} n {h.n.mean():.0f} máx {h.max_peso.max():.4f} coste {h.coste.mean() * 12:.4f} vol {h.bruto.std() * 12 ** .5:.4f} | bruto {out[v]['bruto']:.2f} neto {out[v]['1987-2011']:.2f}"
              + (f" | neutral {h.neutral.max():.0e} real/prevista {(h.bruto ** 2).mean() / h.prevista.mean():.2f} sin converger {h.mal.mean():.3f} obligada {h.obligada.mean():.3f} peso caras {h.caras.mean():.2f} rot caras {h.rot_caras.mean():.3f}" if "neutral" in h else ""))
    print("mejoras", {k: {t: (round(x["dif"], 2), round(x["error"], 2)) for t, x in e.items()} for k, e in out.items() if " - " in k}, "| pasa", out["pasa"], "| s", round(time.time() - t0))


def mide():
    pre = json.loads((RES / "p68_preregistro.json").read_text())
    for f, h in (pre["codigo"] | pre["datos_sha256"]).items():
        assert hashlib.sha256((RES.parent / f).read_bytes()).hexdigest() == h, f"cambió {f}"
    assert not (RES / "p68_resultado.json").exists(), "p68 es una única ejecución"
    a.carga()
    H = corre()
    out, D = resumen(H)
    v = pd.read_csv(RES / "p67_series.csv", header=[0, 1], index_col=0)
    v = v[v.index.notna()]
    out["AMPLIA_corr_con_p67"] = float(np.corrcoef(D["AMPLIA"].neto.values, v[("AMPLIA", "neto")].astype(float).values[-300:])[0, 1])
    out["sin_converger"] = {k: float(D[k].mal.mean()) for k in OPT}
    pd.concat({k: h[["bruto", "neto"]] for k, h in H.items()}, axis=1).to_csv(RES / "p68_series.csv")
    (RES / "p68_resultado.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float))
    print(json.dumps(out, indent=1, ensure_ascii=False, default=float))


if __name__ == "__main__":
    {"solver": solver, "humo": humo, "mide": mide}[sys.argv[1]](*sys.argv[2:])
