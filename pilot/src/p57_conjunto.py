"""Piloto · paso 57: aprender a la vez los pesos de las 26 características y de las 9 señales de noticias (CPZ + OSAP). Pedido por el usuario tras p56.

Método, datos, neutralidad, tope, banda y costes de p51/p54 sin cambios; solo crecen las entradas de 26 a 35. Nada se elige: z 0,1 y theta 0,5 (p51), 100 árboles (p54).
  LINEAL   PRINCIPAL: p51 COSTES con 35 entradas. Se compara con p51 COSTES (26)
  ARBOLES  descriptiva: p54 ARBOLES con 35 entradas. Se compara con p54 ARBOLES (26)
Punto de partida del freno: los 11 temas y noticias como tema 12, a partes iguales y con los signos publicados. Reestimación cada enero con todo lo anterior.
Decisión: 1987-2011; tramo reciente 2004-2011. No se calcula 2012-2016. Etapas: humo_a | humo_b | mide."""
import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p56_noticias as a  # noqa: E402  (fija el último año en 2011)
import p54_velocidades as v  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

c, n, p28, RES, e = v.c, v.n, v.p28, v.RES, a.e
assert c is a.w and v.Y1 == c.Y1 == 2011
v.JS = (100,)
NOT = [a.CATEGORIA.index(x) for x in e.NOTICIAS]
P = {"1987-2011": (1987, 2011), "1987-2003": (1987, 2003), "2004-2011": (2004, 2011)}
OP = v.COSTE


def acumula(theta):
    """p51.acumula con cualquier número de entradas."""
    N, L = n.D["R"].shape[1], n.D["L"]
    m = L[0]["X26"].shape[1]
    K, F, DK, fin = np.zeros((N, m)), [], [], [0]
    for t, q in enumerate(L):
        ix, M = c.matriz(q)
        co, act = q["col"][ix], np.zeros(N, bool)
        act[co] = True
        nue = np.zeros((N, m))
        nue[co] = M if t == 0 else theta * M + (1 - theta) * K[co]
        F.append(nue[co].T @ q["r"][ix])
        d = nue - K
        DK.append(d[act | (np.abs(K).sum(1) > 0)].astype("float32"))
        fin.append(fin[-1] + len(DK[-1]))
        K = nue
    return np.array(F), np.vstack(DK), np.array(fin)


def aprende(F, DK, fin, w, z=v.Z, cst=OP):
    """p54.aprende con cualquier número de entradas. La escala del freno sale siempre de las 26 originales: sin noticias devuelve exactamente p51/p54."""
    T, l0, m = len(F), c.S["lam0"], F.shape[1]
    mu = w @ F
    V = (F - mu).T @ ((F - mu) * w[:, None])
    s, fila = np.trace(V[:26, :26]) / 26, np.repeat(np.arange(T), np.diff(fin))
    A = V + z * s * np.eye(m)
    d0 = np.abs(DK @ l0.astype("float32"))
    k = max(mu @ l0 - cst * w @ np.bincount(fila, d0, T), 0.) / (l0 @ V @ l0)
    eps = 1e-3 * np.abs(DK @ (max(mu @ l0, 1e-6) / (l0 @ V @ l0) * l0).astype("float32")).mean()
    Lc = np.linalg.cholesky(A)

    def f(u):
        l = np.linalg.solve(Lc.T, u)
        d = DK @ l.astype("float32")
        b = np.sqrt(d.astype(float) ** 2 + eps ** 2)
        R = F @ l - cst * np.bincount(fila, b - eps, T)
        rm = w @ R
        x = w * (1 - (R - rm))
        g = F.T @ x - cst * (DK.T @ (x[fila] * d / b).astype("float32")).astype(float) - z * s * (l - k * l0)
        return -(rm - w @ (R - rm) ** 2 / 2 - z * s * ((l - k * l0) @ (l - k * l0)) / 2), -np.linalg.solve(Lc, g)

    o = minimize(f, Lc.T @ np.linalg.solve(A, mu) * .5, jac=True, method="L-BFGS-B", options=dict(maxiter=400, ftol=1e-12, gtol=1e-7))
    return np.linalg.solve(Lc.T, o.x)


v.aprende, c.acumula = aprende, acumula                                   # p54.corre usa estas versiones


def carga(signos=None, vacias=False):
    c.carga(signos)
    a.senales()
    for q in n.D["L"]:
        q["X26"] = np.hstack([q["X26"][:, :26], np.nan_to_num(q["N"][:, NOT]) * (0. if vacias else 1.)])
    sd = np.mean([q["X26"][q["inv"]][:, 26:].mean(1).std() for q in n.D["L"] if 1977 <= q["fecha"].year < 1987]) or 1.   # solo dispersión, no rentabilidad
    c.S["lam0"] = np.concatenate([c.S["lam0"] * 11 / 12, np.ones(len(NOT)) / len(NOT) / sd / 12])


def resumen(H, ref):
    tr, sh = c.tramo, lambda x: p28.met(x)["sharpe"]
    D = {"LINEAL": H["L_0"], "ARBOLES": H["100_mix"]}
    R = {"LINEAL": ref["L_0"], "ARBOLES": ref["100_mix"]}
    out = {}
    for k, h in D.items():
        d = tr(h, 1987, 2011)
        out[k] = {"neto": p28.met(d.neto), "bruto": sh(d.bruto), "coste_anual": float(d.coste.mean() * 12), "rotacion": float(d.rotacion.mean()),
                  **{f"neto {t}": sh(tr(h, *x).neto) for t, x in P.items()}, **{f"con 26 {t}": sh(tr(R[k].to_frame("neto"), *x).neto) for t, x in P.items()}}
        for t, x in P.items():
            y, z = tr(h, *x).neto, tr(R[k].to_frame("neto"), *x).neto
            assert (y.index == z.index).all()
            o, pv, se = c.boot_dif(y.values, z.values)
            out[k][f"dif {t}"] = {"dif": o, "p": pv, "error": se, "corr": float(y.corr(z))}
    l = out["LINEAL"]
    f = {"mejora >= 0,10 en 1987-2011": l["dif 1987-2011"]["dif"] >= .10, "con p < 0,025": l["dif 1987-2011"]["p"] < .025, "mejora > 0 en 2004-2011": l["dif 2004-2011"]["dif"] > 0, "Sharpe neto >= 0,60 en 2004-2011": l["neto 2004-2011"] >= .6}
    out["filtro"], out["pasa"] = {k: bool(x) for k, x in f.items()}, bool(all(f.values()))
    return out


def pesos():
    nom = n.C26 + e.NOTICIAS
    l = pd.DataFrame({y: v.S["LAM"][(0, y)] for y in range(1977, 2012)}, index=nom)
    return l / l.abs().sum()


def referencia():
    r = pd.read_csv(RES / "p54_series.csv", index_col=0)
    r.index = pd.PeriodIndex(r.index, freq="M")
    return r


def base(y):
    F, DK, fin = acumula(v.THETA)
    T = sum(q["fecha"].year < y for q in n.D["L"])
    return F, DK, fin, T, aprende(F[:T], DK[:fin[T]], fin[:T + 1], v.omega(T, 0))


def humo_a():
    t0 = time.time()
    carga(1, vacias=True)
    l = base(1995)[4]
    for q in n.D["L"]:
        q["X26"] = q["X26"][:, :26]
    l26, c.S["lam0"] = None, c.S["lam0"][:26]
    F, DK, fin = acumula(v.THETA)
    T = sum(q["fecha"].year < 1995 for q in n.D["L"])
    l26 = c.aprende(F[:T], DK[:fin[T]], fin[:T + 1], v.Z, OP)
    print("noticias vacías = p51, dif. relativa", float(np.abs(l[:26] - l26).max() / np.abs(l26).max()), "| peso de las vacías", float(np.abs(l[26:]).max() / np.abs(l26).max()))
    carga(1)
    F, DK, fin, T, l0 = base(1995)
    j = 26 + e.NOTICIAS.index("AnnouncementReturn")
    r0 = [q["r"].copy() for q in n.D["L"]]
    for q in n.D["L"]:
        q["r"] = q["r"] + .003 * q["X26"][:, j]
    n.vols()
    l1 = base(1995)[4]
    print("noticia plantada: puesto por peso", int((np.abs(l1) > abs(l1[j])).sum() + 1), "| peso antes y después", round(float(l0[j] / np.abs(l0).sum()), 3), round(float(l1[j] / np.abs(l1).sum()), 3))
    g = np.random.default_rng(4)
    for q, r in zip(n.D["L"], r0):
        q["r"] = r if q["fecha"].year < 1995 else g.normal(0, .1, len(r))
    n.vols()
    print("información futura, dif. máx.", float(np.abs(base(1995)[4] - l0).max()), "| s", round(time.time() - t0))


def humo_b():
    t0 = time.time()
    carga(1)
    H, _ = v.corre()
    # referencia placebo con las mismas rentabilidades y 26 entradas
    for q in n.D["L"]:
        q["X26"], q["s"] = q["X26"][:, :26], {}
    c.S["lam0"] = c.S["lam0"][:26]
    P35 = pesos()
    H26, _ = v.corre()
    out = resumen(H, pd.DataFrame({k: h.neto for k, h in H26.items()}))
    for k in ("LINEAL", "ARBOLES"):
        print(k, "placebo bruto", round(out[k]["bruto"], 2), "rot", round(out[k]["rotacion"], 3), "| error de la diferencia", {t: round(out[k][f"dif {t}"]["error"], 2) for t in P}, "corr", round(out[k]["dif 1987-2011"]["corr"], 2))
    h = H["L_0"]
    print("neutral", h.neto_mercado.max(), h.beta.max(), "máx", h.max_peso.max(), "| peso noticias placebo", P35.loc[e.NOTICIAS].abs().sum()[[1987, 2004, 2011]].round(2).to_dict(), "| pasa", out["pasa"], "| s", round(time.time() - t0))


def mide():
    pre = json.loads((RES / "p57_preregistro.json").read_text())
    for f, h in (pre["codigo"] | pre["datos_sha256"]).items():
        assert hashlib.sha256((RES.parent / f).read_bytes()).hexdigest() == h, f"cambió {f}"
    assert not (RES / "p57_resultado.json").exists(), "p57 es una única ejecución"
    carga()
    H, _ = v.corre()
    out = resumen(H, referencia())
    l = pesos()
    out["peso_noticias"] = {str(y): float(l.loc[e.NOTICIAS, y].abs().sum()) for y in (1977, 1987, 1995, 2004, 2011)}
    out["pesos_noticias_detalle"] = {str(y): l.loc[e.NOTICIAS, y].round(3).to_dict() for y in (1987, 2004, 2011)}
    pd.DataFrame({k: h.neto for k, h in H.items()}).to_csv(RES / "p57_series.csv")
    l.to_csv(RES / "p57_pesos.csv")
    (RES / "p57_resultado.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float))
    print(json.dumps(out, indent=1, ensure_ascii=False, default=float))


if __name__ == "__main__":
    {"humo_a": humo_a, "humo_b": humo_b, "mide": mide}[sys.argv[1]]()
