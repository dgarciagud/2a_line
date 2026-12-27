"""Piloto · paso 69: escalera de modelos de predicción en las 800 más negociadas, con el optimizador de p68. CPZ.

Solo cambia quién predice; empresas (AMPLIA de p67), costes por acción, riesgo, límites, gamma y kappa son los de p68.
  M0  partes iguales (es AMPLIA_OPT de p68)
  M1  Fama-MacBeth (Lewellen): media de los coeficientes de una regresión por mes
  M2  OLS conjunta, cada mes pesa lo mismo (control: predicciones parecidas a las de M1, corr > 0,95)
  M3  ridge; freno elegido cada enero por IC en los 60 últimos meses del pasado
  M4  LightGBM con los parámetros fijos de p49 (300 árboles, profundidad 3)
Entradas: 26 características. Objetivo: rentabilidad del mes siguiente neutral a mercado y beta, en unidades de volatilidad. Se reentrena cada enero con todo lo anterior desde 1967.
Escala de la predicción para el optimizador: pendiente sobre las predicciones pasadas ya fuera de muestra (desde 1977); en M0, la de p68.
Peldaño: se sube si la mejora mensual de IC tiene t NW(6) >= 2 en 1977-2003. Se calculan y se publican todos los peldaños.
Descriptivo: la misma escalera en las 500 mayores (prefijo 500_). Etapas: humo semilla prima forma | futuro | mide. Preregistro: results/p69_preregistro.json."""
import hashlib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p68_amplia_opt as b  # noqa: E402
import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import rankdata  # noqa: E402

a, n, p28, RES, boot_dif, tramo, resid, P = b.a, b.n, b.p28, b.RES, b.boot_dif, b.tramo, b.resid, b.P
Y0, Y1, FRENOS, VAL = 1977, 2011, (.001, .01, .1, 1., 10.), 60
MOD, GR = ("M1", "M2", "M3", "M4"), {"800": "AMPLIA", "500": "IGUAL"}
PRE = {}                                                                  # (grupo, modelo) -> {mes k: predicción}
prepara68 = b.prepara


def monta():
    """Guarda por grupo las matrices de p68.prepara y los momentos de cada mes."""
    for g, u in GR.items():
        ks = prepara68(u)
        for q in n.D["L"]:
            o = q["o"]
            N = len(o["ix"])
            o["F"] = q["X26"][o["ix"]].astype("float32")
            o["XX"], o["Xy"] = o["X"].T @ o["X"] / N, o["X"].T @ o["y"] / N
            o["fm"] = np.linalg.lstsq(o["X"], o["y"], rcond=None)[0]
            q.setdefault("O", {})[g] = o
        PRE[(g, "M0")] = {k: q["O"][g]["x"] for k, q in enumerate(n.D["L"]) if q["fecha"].year >= Y0}
        PRE[(g, "k0")] = ks


def ic(x, y):
    return np.corrcoef(rankdata(x), rankdata(y))[0, 1]


def predice(t):
    g, m, y = t
    L = n.D["L"]
    tr = [q["O"][g] for q in L if q["fecha"].year < y]
    te = {k: q["O"][g] for k, q in enumerate(L) if q["fecha"].year == y}
    I, info = np.eye(26), None
    if m == "M1":
        c = np.mean([o["fm"] for o in tr], 0)
    elif m == "M2":
        c = np.linalg.lstsq(np.mean([o["XX"] for o in tr], 0), np.mean([o["Xy"] for o in tr], 0), rcond=None)[0]
    elif m == "M3":
        A, B = np.mean([o["XX"] for o in tr[:-VAL]], 0), np.mean([o["Xy"] for o in tr[:-VAL]], 0)
        info = max(FRENOS, key=lambda f: np.mean([ic(o["X"] @ np.linalg.solve(A + f * I, B), o["y"]) for o in tr[-VAL:]]))
        c = np.linalg.solve(np.mean([o["XX"] for o in tr], 0) + info * I, np.mean([o["Xy"] for o in tr], 0))
    else:
        w = np.concatenate([np.full(len(o["y"]), 1000 / len(o["y"]), "float32") for o in tr])
        f = lgb.train(n.LGB, lgb.Dataset(np.vstack([o["F"] for o in tr]), np.concatenate([o["y"] for o in tr]).astype("float32"), weight=w), n.ARBOLES)
        out = {}
        for k, o in te.items():
            z = f.predict(o["F"])
            out[k] = resid(o["G"] / o["s"][:, None], z - z.mean())
        return t, out, info
    return t, {k: o["X"] @ c for k, o in te.items()}, info


def modelos():
    ks = [(g, m, y) for m in reversed(MOD) for y in range(Y1, Y0 - 1, -1) for g in GR]
    fr = {}
    with ProcessPoolExecutor(4, mp_context=get_context("fork")) as ex:
        for (g, m, y), o, i in ex.map(predice, ks):
            PRE.setdefault((g, m), {}).update(o)
            if m == "M3":
                fr[(g, y)] = i
    for g in GR:                                                          # misma escala cada mes para M1-M4
        for m in MOD:
            PRE[(g, m)] = {k: (x / x.std() if x.std() > 0 else x) for k, x in PRE[(g, m)].items()}
    return fr


def prepara(nom):
    """Sustituye a p68.prepara: pone en q['o'] el grupo y la alfa del peldaño."""
    g, m = nom.split("_")
    L, an = n.D["L"], np.array([q["fecha"].year for q in n.D["L"]])
    S = {k: (x @ x, x @ L[k]["O"][g]["y"]) for k, x in PRE[(g, m)].items()}
    for k, q in enumerate(L):
        q["o"] = q["O"][g]
    for y in range(b.INI, Y1 + 1):
        A = np.array([s for k, s in S.items() if an[k] < y]).sum(0)
        pen = PRE[(g, "k0")][y] if m == "M0" else max(A[1] / A[0], 0.)
        for k in np.flatnonzero(an == y):
            L[k]["o"]["alfa"] = L[k]["o"]["s"] * PRE[(g, m)][k] * pen


def corre():
    b.prepara = prepara
    nom = [f"{g}_{m}" for g in GR for m in ("M0",) + MOD]
    b.OPT.update({v: (v, True) for v in nom})
    with ProcessPoolExecutor(4, mp_context=get_context("fork")) as ex:
        o, r = ex.map(b.simula, nom), ex.map(a.simula, ("AMPLIA",))
        return dict(o) | dict(r)


def resumen(H):
    L, sh = n.D["L"], lambda x: p28.met(x)["sharpe"]
    ks = [k for k, q in enumerate(L) if q["fecha"].year >= Y0]
    IC = pd.DataFrame({f"{g}_{m}": [ic(PRE[(g, m)][k], L[k]["O"][g]["y"]) for k in ks] for g in GR for m in ("M0",) + MOD}, index=[L[k]["mes"] for k in ks]).fillna(0.)
    tt = lambda x: {"media": float(x.mean()), "t": float(p28.nw_t(x.values))}  # noqa: E731
    pz = {"1977-2003": (1977, 2003), "1987-2003": (1987, 2003), "2004-2011": (2004, 2011)}
    out = {"IC": {v: {k: tt(tramo(IC, *z)[v]) for k, z in pz.items()} for v in IC}, "escalera": {}, "final": {}}
    for g in GR:
        ac, e = "M0", {}
        for m in MOD:
            d = tramo(IC, 1977, 2003)
            e[f"{m} frente a {ac}"] = x = tt(d[f"{g}_{m}"] - d[f"{g}_{ac}"])
            e[f"{m} frente a {ac}"]["2004-2011"] = tt(tramo(IC, 2004, 2011)[f"{g}_{m}"] - tramo(IC, 2004, 2011)[f"{g}_{ac}"])
            if x["t"] >= 2:
                ac = m
        out["escalera"][g], out["final"][g] = e, ac
    out["corr_M1_M2"] = {g: float(np.mean([np.corrcoef(PRE[(g, "M1")][k], PRE[(g, "M2")][k])[0, 1] for k in ks])) for g in GR}
    D = {v: tramo(h, 1987, Y1) for v, h in H.items()}
    out["carteras"] = {v: {k: sh(tramo(h, *z).neto) for k, z in P.items()} | {"bruto": sh(h.bruto), "bruto 2004-2011": sh(tramo(h, 2004, 2011).bruto), "t_NW6": p28.met(h.neto)["t_NW6"], "coste_anual": float(h.coste.mean() * 12), "rotacion": float(h.rotacion.mean()), "gross": float(h.gross.mean()), "vol": float(h.neto.std() * 12 ** .5)} for v, h in D.items()}
    F = f"800_{out['final']['800']}"
    out["difs"] = {}
    for x, y in {(F, "500_M0"), (F, "AMPLIA"), (F, "800_M0")} | {(f"800_{m}", "800_M0") for m in MOD} | {(f"800_{m}", f"500_{m}") for m in ("M0",) + MOD}:
        if x != y:
            out["difs"][f"{x} - {y}"] = {}
            for k, z in P.items():
                o, pv, se = boot_dif(tramo(D[x], *z).neto.values, tramo(D[y], *z).neto.values)
                out["difs"][f"{x} - {y}"][k] = {"dif": o, "p": pv, "error": se}
    e, r = out["difs"][f"{F} - 500_M0"], out["difs"][f"{F} - AMPLIA"]
    f = {"mejora >= 0,10 sobre las 500 con partes iguales y optimizador, 1987-2011": e["1987-2011"]["dif"] >= .1, "también en 2004-2011": e["2004-2011"]["dif"] > 0, "gana a las 800 con regla en 2004-2011": r["2004-2011"]["dif"] > 0,
         "Sharpe neto >= 0,60 en 2004-2011": out["carteras"][F]["2004-2011"] >= .6}
    if F != "800_M0":
        f["gana a M0 en 2004-2011"] = out["difs"][f"{F} - 800_M0"]["2004-2011"]["dif"] > 0
    out["filtro"], out["pasa"] = {k: bool(v) for k, v in f.items()}, bool(all(f.values()))
    return out, D, IC


# ---------------------------------------------------------------- comprobaciones
def humo(sem=1, prima=.0025, forma="lineal"):
    """Signo de cada mes al azar + prima conocida: en partes iguales ('lineal'), en un solo tema ('tema') o en una combinación que ningún modelo lineal ve ('cruce')."""
    t0 = time.time()
    a.carga(int(sem))
    for q in n.D["L"]:
        z = {"lineal": q["s"]["x"], "tema": q["X26"][:, 0], "cruce": np.sign(q["X26"][:, 0]) * q["X26"][:, n.C26.index("r12_2")]}[forma]
        q["r"] = q["r"] + float(prima) * q["vol"] * (z - z.mean()) / z.std()
    monta()
    fr = modelos()
    t1 = time.time()
    out, D, IC = resumen(corre())
    print("==", sem, prima, forma, "final", out["final"], "corr M1-M2", {g: round(x, 3) for g, x in out["corr_M1_M2"].items()}, "freno", pd.Series(fr).value_counts().to_dict())
    print({k: (round(x["media"], 4), round(x["t"], 1)) for k, x in out["escalera"]["800"].items()}, "| error de la mejora de IC frente a M0:", {m: round(float((tramo(IC, 1977, 2003)[f"800_{m}"] - tramo(IC, 1977, 2003)["800_M0"]).std() / 324 ** .5), 4) for m in MOD})
    for v, e in out["carteras"].items():
        h = D[v]
        print(f"{v:7s} IC {out['IC'][v]['1987-2003']['media'] if v in out['IC'] else 0:.4f} neto {e['1987-2011']:.2f} ({e['2004-2011']:.2f}) bruto {e['bruto']:.2f} rot {e['rotacion']:.2f} coste {e['coste_anual']:.4f} gross {e['gross']:.2f}" + (f" neutral {h.neutral.max():.0e} sin converger {h.mal.mean():.3f} real/prev {(h.bruto ** 2).mean() / h.prevista.mean():.2f}" if "mal" in h else ""))
    print("errores", {k: {t: round(x["error"], 2) for t, x in e.items()} for k, e in out["difs"].items() if k.endswith("800_M0") or k.endswith("500_M0")}, "| s", round(t1 - t0), round(time.time() - t0))


def futuro():
    a.carga(1)
    b.planta(.0025)
    n.vols(), monta()
    A = {m: predice(("800", m, 1995))[1] for m in MOD}
    b.prepara = prepara
    g = np.random.default_rng(7)
    for q in n.D["L"]:
        if q["fecha"].year >= 1995:
            q["r"] = g.normal(0, .1, len(q["r"]))
    n.vols(), monta()
    k0 = min(A["M1"])
    print("información futura, enero de 1995, dif. máx.", {m: float(np.abs(predice(("800", m, 1995))[1][k0] - A[m][k0]).max()) for m in MOD})


def mide():
    pre = json.loads((RES / "p69_preregistro.json").read_text())
    for f, h in (pre["codigo"] | pre["datos_sha256"]).items():
        assert hashlib.sha256((RES.parent / f).read_bytes()).hexdigest() == h, f"cambió {f}"
    assert not (RES / "p69_resultado.json").exists(), "p69 es una única ejecución"
    a.carga()
    monta()
    fr = modelos()
    H = corre()
    out, D, IC = resumen(H)
    out["freno_ridge_800"] = {y: f for (g, y), f in fr.items() if g == "800"}
    out["sin_converger"] = {k: float(h.mal.mean()) for k, h in D.items() if "mal" in h}
    pd.concat({k: h[["bruto", "neto"]] for k, h in H.items()}, axis=1).to_csv(RES / "p69_series.csv")
    IC.to_csv(RES / "p69_ic.csv")
    (RES / "p69_resultado.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float))
    print(json.dumps(out, indent=1, ensure_ascii=False, default=float))


if __name__ == "__main__":
    {"humo": humo, "futuro": futuro, "mide": mide}[sys.argv[1]](*sys.argv[2:])
